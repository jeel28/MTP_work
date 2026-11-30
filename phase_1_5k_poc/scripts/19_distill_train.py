#!/usr/bin/env python3
"""
Script 19: Distil CLIP ViT-B/32 (image tower) into MobileNetV3-Small / EfficientNet-B0.

Uses ONLY cached teacher outputs from script 18 - CLIP is never run during training.

Student : ImageNet-initialised backbone (fine-tuned) + MLP projection to CLIP's 512-d space.
Text    : frozen CLIP text embeddings (cached) - only the image tower is replaced.

Losses (each can be switched on/off):
  cos  : 1 - cos(student_img, teacher_img)
  con  : symmetric InfoNCE between student image embeds and the (cached) CLIP caption embeds
  sim  : KL between teacher and student image->caption similarity distributions (in-batch)

Model selection: best epoch on the held-out train2014 'val' split (R@1 sum), never on test data.
Test: the same 5000 val2014 images / the same 1000-image random test splits as scripts 11-16
(torch.Generator seed s -> randperm(5000)[4000:], s = 0..9).

Examples:
  python 19_distill_train.py --arch mobilenet_v3_small --losses cos --name mb_cos --seed 0
  python 19_distill_train.py --arch efficientnet_b0 --losses cos,con,sim --name eb0_all --seed 0
  python 19_distill_train.py --arch mobilenet_v3_small --limit-suffix _limit --epochs 2 --no-test --name smoke
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / 'mtp_cache'
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLIP_SCALE = 100.0   # CLIP's own logit scale


# ----------------------------------------------------------------------------
# Student
# ----------------------------------------------------------------------------

class Student(nn.Module):
    def __init__(self, arch, dim=512, hidden=1024, pretrained=True):
        super().__init__()
        if arch == 'mobilenet_v3_small':
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            feat = 576
        elif arch == 'mobilenet_v3_large':
            m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
            feat = 960
        elif arch == 'efficientnet_b0':
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            feat = 1280
        else:
            raise ValueError(arch)
        m.classifier = nn.Identity()
        self.backbone = m
        self.proj = nn.Sequential(nn.Linear(feat, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.register_buffer('mean', IMNET_MEAN.clone())
        self.register_buffer('std', IMNET_STD.clone())

    def forward(self, u8):
        x = (u8.float() / 255.0 - self.mean) / self.std
        return F.normalize(self.proj(self.backbone(x)), dim=-1)


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------

def loss_cos(s, t_img):
    return (1.0 - (s * t_img).sum(-1)).mean()


def loss_con(s, t_txt):
    logits = CLIP_SCALE * s @ t_txt.T
    y = torch.arange(s.size(0), device=s.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def loss_sim(s, t_img, t_txt):
    with torch.no_grad():
        p = F.softmax(CLIP_SCALE * t_img @ t_txt.T, dim=-1)
        p2 = F.softmax(CLIP_SCALE * t_txt @ t_img.T, dim=-1)
    ls = F.log_softmax(CLIP_SCALE * s @ t_txt.T, dim=-1)
    ls2 = F.log_softmax(CLIP_SCALE * t_txt @ s.T, dim=-1)
    return (F.kl_div(ls, p, reduction='batchmean') + F.kl_div(ls2, p2, reduction='batchmean')) / 2


# ----------------------------------------------------------------------------
# Retrieval metrics (identical to script 11)
# ----------------------------------------------------------------------------

def retrieval(zi, zt):
    sim = zi @ zt.T
    tgt = torch.arange(len(zi))
    i2t = sim.argsort(1, descending=True)
    t2i = sim.T.argsort(1, descending=True)
    r = lambda o, k: (o[:, :k] == tgt.unsqueeze(1)).any(1).float().mean().item() * 100
    return {'i2t_r1': r(i2t, 1), 'i2t_r5': r(i2t, 5), 'i2t_r10': r(i2t, 10),
            't2i_r1': r(t2i, 1), 't2i_r5': r(t2i, 5), 't2i_r10': r(t2i, 10)}


@torch.no_grad()
def embed(model, u8, device, bs=256):
    model.eval()
    out = [model(u8[i:i + bs].to(device)).float().cpu() for i in range(0, len(u8), bs)]
    return torch.cat(out)


def test_splits(n=5000, seeds=range(10)):
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        yield s, torch.randperm(n, generator=g)[4000:]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='mobilenet_v3_small', choices=['mobilenet_v3_small', 'mobilenet_v3_large', 'efficientnet_b0'])
    ap.add_argument('--losses', default='cos,con,sim')
    ap.add_argument('--w', default='1,1,1', help='weights for cos,con,sim')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-train', type=int, default=0, help='use only the first n training images (0 = all)')
    ap.add_argument('--extra-cache', default='', help='optional extra training cache (same format as train.pt, e.g. '
                    'cc3m_10000.pt from script 27); its first --n-extra images are appended to the COCO training set')
    ap.add_argument('--n-extra', type=int, default=0, help='number of images to take from --extra-cache (0 = all)')
    ap.add_argument('--name', required=True)
    ap.add_argument('--limit-suffix', default='', help="'_limit' to use the small sanity cache")
    ap.add_argument('--no-test', action='store_true')
    ap.add_argument('--no-pretrained', action='store_true')
    ap.add_argument('--cache-dir', default=str(CACHE))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    losses = args.losses.split(',')
    w = dict(zip(['cos', 'con', 'sim'], [float(x) for x in args.w.split(',')]))
    cdir = Path(args.cache_dir)

    tr = torch.load(cdir / f'train{args.limit_suffix}.pt', weights_only=False, mmap=True)
    va = torch.load(cdir / f'val{args.limit_suffix}.pt', weights_only=False)
    if args.n_train:
        for k in ('images_u8', 'teacher_img', 'teacher_txt'):
            tr[k] = tr[k][:args.n_train]
    if args.extra_cache:                                     # optional: append images from another cache (e.g. CC3M)
        ex = torch.load(args.extra_cache, weights_only=False, mmap=True)
        n_ex = args.n_extra or len(ex['images_u8'])
        for k in ('images_u8', 'teacher_img', 'teacher_txt'):
            tr[k] = torch.cat([tr[k], ex[k][:n_ex]])
        print(f'appended {n_ex} images from {args.extra_cache}', flush=True)
        del ex
    n = len(tr['images_u8'])
    print(f'device {device}  train {n}  val {len(va["images_u8"])}  losses {losses}  arch {args.arch}', flush=True)

    model = Student(args.arch, pretrained=not args.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = n // args.bs
    total = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / total)))

    t_img_all, t_txt_all, u8_all = tr['teacher_img'], tr['teacher_txt'], tr['images_u8']
    val_img = va['images_u8']
    val_txt = va['teacher_txt'][:, 0]                       # first caption, like the test protocol

    history, best, best_state, best_ep = [], -1.0, None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        run = {k: 0.0 for k in losses}
        te = time.time()
        for it in range(steps_per_ep):
            idx = perm[it * args.bs:(it + 1) * args.bs]
            x = u8_all[idx].to(device)
            flip = torch.rand(len(idx)) < 0.5                # horizontal flip augmentation
            x = torch.where(flip.view(-1, 1, 1, 1).to(device), x.flip(-1), x)
            t_img = t_img_all[idx].to(device)
            cap = torch.randint(0, 5, (len(idx),))
            t_txt = t_txt_all[idx, cap].to(device)
            s = model(x)
            parts = {}
            if 'cos' in losses:
                parts['cos'] = loss_cos(s, t_img)
            if 'con' in losses:
                parts['con'] = loss_con(s, t_txt)
            if 'sim' in losses:
                parts['sim'] = loss_sim(s, t_img, t_txt)
            loss = sum(w[k] * v for k, v in parts.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                run[k] += v.item()
        zv = embed(model, val_img, device)
        m = retrieval(zv, val_txt)
        score = m['i2t_r1'] + m['t2i_r1']
        rec = {'epoch': ep + 1, 'seconds': time.time() - te, 'val': m,
               **{f'loss_{k}': v / steps_per_ep for k, v in run.items()}}
        history.append(rec)
        print(f'ep {ep + 1:2d}/{args.epochs}  ' + '  '.join(f'{k} {v / steps_per_ep:.4f}' for k, v in run.items())
              + f'  | val i2t R@1 {m["i2t_r1"]:.1f} t2i R@1 {m["t2i_r1"]:.1f}  ({rec["seconds"]:.0f}s)', flush=True)
        if score > best:
            best, best_ep, best_state = score, ep, copy.deepcopy(model.state_dict())
            # persist the best weights + history every time they improve, so an interrupted
            # run (sleep, kill, crash) still leaves a usable checkpoint
            ck = ROOT / 'results' / 'distill' / 'ckpt'
            ck.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ck / f'{args.name}.partial.pt')
        json.dump({'config': vars(args), 'history': history, 'best_epoch_so_far': best_ep + 1, 'status': 'running'},
                  open(ROOT / 'results' / 'distill' / f'{args.name}.progress.json', 'w'), indent=2)
    train_seconds = time.time() - t0
    model.load_state_dict(best_state)

    result = {'config': vars(args), 'params': n_params, 'train_seconds': train_seconds,
              'best_epoch': best_ep + 1, 'history': history, 'n_train': n}

    if not args.no_test:
        ev = torch.load(cdir / 'eval.pt', weights_only=False)
        zs = embed(model, ev['images_u8'], device)
        zt, ct = ev['teacher_img'], ev['caption_emb']
        per_split, ref, cos_to_teacher = [], [], (zs * zt).sum(-1).mean().item()
        for s, idx in test_splits(len(zs)):
            per_split.append({'split_seed': s, **retrieval(zs[idx], ct[idx])})
            ref.append({'split_seed': s, **retrieval(zt[idx], ct[idx])})
        keys = ['i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10']
        summ = lambda rows: {k: {'mean': float(np.mean([r[k] for r in rows])), 'std': float(np.std([r[k] for r in rows]))} for k in keys}
        result['test'] = {'student': summ(per_split), 'teacher_clip_zero_shot': summ(ref),
                          'cos_to_teacher': cos_to_teacher, 'per_split': per_split}
        print('\nTEST (10 splits x 1000 images)')
        for k in keys:
            print(f'  {k}: student {result["test"]["student"][k]["mean"]:.2f} +- {result["test"]["student"][k]["std"]:.2f}'
                  f'   teacher {result["test"]["teacher_clip_zero_shot"][k]["mean"]:.2f}')
        print(f'  cos(student, teacher) = {cos_to_teacher:.4f}')

    out = ROOT / 'results' / 'distill'
    (out / 'ckpt').mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / 'ckpt' / f'{args.name}.pt')
    json.dump(result, open(out / f'{args.name}.json', 'w'), indent=2)
    print(f'saved {out / (args.name + ".json")}   params {n_params / 1e6:.2f}M   train {train_seconds / 60:.1f} min')


if __name__ == '__main__':
    main()
