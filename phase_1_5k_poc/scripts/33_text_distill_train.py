"""
33_text_distill_train.py
-------------------------
Distil CLIP ViT-B/32's TEXT tower (about 63M parameters) into a small causal transformer (about 17.5M parameters).

Training signal comes only from cached CLIP embeddings (nothing from CLIP is re-run, except a 20-caption sanity check):
  cos : 1 - cosine(student_text, CLIP_text)                       (match the teacher's caption embedding)
  con : symmetric InfoNCE between student_text and CLIP IMAGE embeddings of the paired images
        (scale 100; keeps the text student aligned to the image space the image students are trained to reproduce)
Data (captions + the cached embeddings of their images / captions):
  COCO train2014 20K images x 5 captions   (train.pt order; captions from captions_train2014.json, annotation order)
  optional extra: CC3M cache (--extra-cache), 1 caption per image
Model selection: the best epoch on 1K held-out train2014 images (val.pt), 1 caption each, by CLIP-image <-> text-student
R@1 (i2t + t2i). The test sets (COCO val2014 5K, Flickr30k) are never used here.

The student starts from a PCA projection of CLIP's own token and position embeddings (top-d directions of the CLIP
token-embedding matrix); this is the only thing copied from CLIP's weights. The transformer layers are random.

Usage:  HF_HUB_OFFLINE=1 python3 33_text_distill_train.py --name tt_w256_l6_s0 [--extra-cache ~/mtp_cache/cc3m_50000.pt]
Output: results/distill/ckpt/<name>.pt, results/distill/<name>.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / 'mtp_cache'
DIST = ROOT / 'results' / 'distill'
ANN = ROOT.parent / 'data' / 'coco' / 'annotations' / 'captions_train2014.json'
CLIP_ID = 'openai/clip-vit-base-patch32'
CTX = 77


class TextStudent(nn.Module):
    def __init__(self, d=256, layers=6, heads=4, vocab=49408, init=None):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(CTX, d) * 0.01)
        if init is not None:
            self.tok.weight.data.copy_(init[0])
            self.pos.data.copy_(init[1])
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, 512, bias=False)

    def forward(self, ids, lengths):
        # ids [B,T] (T <= 77), lengths [B] = number of real tokens including EOT. Causal attention, read the EOT position,
        # exactly like CLIP, so padding after EOT never influences the output and no padding mask is needed.
        T = ids.size(1)
        x = self.tok(ids) + self.pos[:T]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
        x = self.ln(self.enc(x, mask=mask))
        x = x[torch.arange(ids.size(0), device=ids.device), lengths - 1]
        return F.normalize(self.proj(x), dim=-1)


def tokenize(tok, texts):
    out = tok(texts, padding='max_length', max_length=CTX, truncation=True, return_tensors='pt')
    return out['input_ids'].to(torch.int32), out['attention_mask'].sum(1).to(torch.int16)


@torch.no_grad()
def embed_text(model, ids, lens, device, bs=512):
    model.eval()
    out = []
    for i in range(0, len(ids), bs):
        l = lens[i:i + bs].long().to(device)
        t = ids[i:i + bs, :int(l.max())].long().to(device)
        out.append(model(t, l).float().cpu())
    return torch.cat(out)


def r1(zi, zt):
    s = zi @ zt.T
    ar = torch.arange(len(zi))
    return 100 * (s.argmax(1) == ar).float().mean().item(), 100 * (s.argmax(0) == ar).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--width', type=int, default=256)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--extra-cache', default=None)
    ap.add_argument('--n-extra', type=int, default=0)
    ap.add_argument('--no-pca-init', action='store_true')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    clip = CLIPModel.from_pretrained(CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(CLIP_ID)

    # ---- captions + cached teacher embeddings ----
    ann = json.load(open(ANN))
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())

    def coco_split(fname):
        d = torch.load(CACHE / fname, weights_only=False, mmap=True)
        texts = [c for i in d['coco_ids'] for c in caps[int(i)][:5]]
        ti = d['teacher_img'].float().repeat_interleave(5, 0)
        tt = d['teacher_txt'].float().reshape(-1, 512)
        assert len(texts) == len(ti) == len(tt), (len(texts), len(ti), len(tt))
        return texts, ti, tt

    tr_txt, tr_img, tr_tt = coco_split('train.pt')
    va_txt, va_img, va_tt = coco_split('val.pt')
    # keep 1 caption per val image for model selection
    sel = torch.arange(0, len(va_txt), 5)
    va_txt, va_img, va_tt = [va_txt[i] for i in sel], va_img[sel], va_tt[sel]
    n_coco_caps = len(tr_txt)
    if args.extra_cache:
        ex = torch.load(args.extra_cache, weights_only=False, mmap=True)
        n = args.n_extra or len(ex['captions'])
        tr_txt += list(ex['captions'][:n])
        tr_img = torch.cat([tr_img, ex['teacher_img'][:n].float()])
        tr_tt = torch.cat([tr_tt, ex['teacher_txt'][:n, 0].float()])
        print(f'extra captions: {n}', flush=True)
    print(f'train captions: {len(tr_txt)} (COCO {n_coco_caps}); val captions: {len(va_txt)}', flush=True)

    # sanity check: the cached teacher text embeddings really belong to these caption strings
    with torch.no_grad():
        ids = tok(va_txt[:20], padding=True, return_tensors='pt')
        pooled = clip.text_model(input_ids=ids['input_ids'], attention_mask=ids['attention_mask']).pooler_output
        z = F.normalize(clip.text_projection(pooled), dim=-1)
        cos = (z * F.normalize(va_tt[:20], dim=-1)).sum(1)
    print(f'sanity: cosine(CLIP text recomputed, cached) min {cos.min():.4f}', flush=True)
    assert cos.min() > 0.99, 'caption order does not match cached teacher embeddings'

    tr_ids, tr_len = tokenize(tok, tr_txt)
    va_ids, va_len = tokenize(tok, va_txt)
    tr_img, tr_tt = F.normalize(tr_img, dim=-1), F.normalize(tr_tt, dim=-1)
    va_img, va_tt = F.normalize(va_img, dim=-1), F.normalize(va_tt, dim=-1)

    # ---- model ----
    init = None
    if not args.no_pca_init:
        W = clip.text_model.embeddings.token_embedding.weight.detach().float()
        Wp = clip.text_model.embeddings.position_embedding.weight.detach().float()
        mu = W.mean(0, keepdim=True)
        _, _, Vh = torch.linalg.svd(W - mu, full_matrices=False)
        P = Vh[:args.width].T                                   # [512, d]
        tokw, posw = (W - mu) @ P, (Wp - mu) @ P
        scale = 0.05 / tokw.std()
        init = (tokw * scale, posw * scale)
    model = TextStudent(args.width, args.layers, args.heads, init=init).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'text student: width {args.width}, layers {args.layers}, params {n_par / 1e6:.2f}M '
          f'(CLIP text tower: {sum(p.numel() for p in clip.text_model.parameters()) / 1e6:.1f}M '
          f'+ proj {clip.text_projection.weight.numel() / 1e6:.2f}M)', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    N = len(tr_ids)
    spe = N // args.bs
    total, warm = spe * args.epochs, 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    best, best_ep, hist, t0 = -1, -1, [], time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(N)
        tot = 0.0
        for b in range(spe):
            ix = perm[b * args.bs:(b + 1) * args.bs]
            l = tr_len[ix].long().to(device)
            t = tr_ids[ix, :int(l.max())].long().to(device)
            z = model(t, l)
            ti, tt = tr_img[ix].to(device), tr_tt[ix].to(device)
            lcos = (1 - (z * tt).sum(1)).mean()
            lg = 100 * ti @ z.T
            lab = torch.arange(len(ix), device=device)
            lcon = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
            loss = lcos + lcon
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        zv = embed_text(model, va_ids, va_len, device)
        vcos = (zv * va_tt).sum(1).mean().item()
        a, c = r1(va_img, zv)
        score = a + c
        hist.append({'epoch': ep + 1, 'train_loss': tot / spe, 'val_cos_to_clip_text': vcos,
                     'val_i2t_r1_with_clip_image': a, 'val_t2i_r1_with_clip_image': c})
        print(f'ep {ep + 1:2d} loss {tot / spe:.3f} | val cos {vcos:.3f} R@1 i2t/t2i (CLIP image) {a:.1f}/{c:.1f} | '
              f'{time.time() - t0:.0f}s', flush=True)
        if score > best:
            best, best_ep = score, ep + 1
            (DIST / 'ckpt').mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), DIST / 'ckpt' / f'{args.name}.pt')
    zv = None
    # reference for the val protocol: the real CLIP text tower
    a0, c0 = r1(va_img, va_tt)
    json.dump({'config': vars(args) | {'params_m': n_par / 1e6}, 'best_epoch': best_ep, 'history': hist,
               'val_reference_clip_text_r1': [a0, c0], 'seconds': time.time() - t0},
              open(DIST / f'{args.name}.json', 'w'), indent=2)
    print(f'done. best epoch {best_ep}; reference CLIP text on the same val protocol: R@1 {a0:.1f}/{c0:.1f}', flush=True)


if __name__ == '__main__':
    main()
