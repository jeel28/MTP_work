"""
24_eval_5caption.py
-------------------
Standard COCO retrieval protocol with ALL 5 captions per image, reported next to the
1-caption numbers used so far.

Per 1000-image split (same 10 random splits as scripts 19/23):
  - gallery: 1000 images and their 5000 captions
  - i2t: each image is a query; a hit if ANY of its 5 captions is in the top-K of 5000
  - t2i: each of the 5000 captions is a query; a hit if its image is in the top-K of 1000

Models evaluated (all on the same 5,000 cached val2014 images, ~/mtp_cache/eval.pt):
  - CLIP ViT-B/32 teacher (own text tower)
  - every distilled student checkpoint in results/distill/ckpt (frozen CLIP text tower)
  - TinyCLIP ViT-8M/16 (own text tower)
Nothing is written outside the project folder (caption embeddings are recomputed in memory).

Sanity check built in: the 1-caption protocol on CLIP must give i2t R@1 51.95 / t2i R@1 47.86.

Usage:
  python3 24_eval_5caption.py
Output: results/distill/fivecap_results.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / 'mtp_cache'
DIST = ROOT / 'results' / 'distill'
ANN = ROOT.parent / 'data' / 'coco' / 'annotations' / 'captions_val2014.json'
KEYS = ['i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10']
CLIP_ID = 'openai/clip-vit-base-patch32'
TINY_ID = 'wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M'
STUDENTS = (['mb_all_s0', 'mb_all_s1', 'mb_all_s2', 'mb_cos_con_s0', 'mb_cos_con_s1', 'mb_cos_con_s2',
             'mb_con_s0', 'mb_con_s1', 'mb_con_s2', 'mb_cos_s0', 'eb0_all_s0', 'eb0_all_s1', 'eb0_all_s2'])


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


distill = load_module('distill', '19_distill_train.py')      # Student, embed, test_splits
ref = load_module('ref', '23_eval_reference_model.py')       # ImageTower, embed_images, embed_texts


def retrieval_multi(zi, zt, ncap):
    """zi: [N, d] images, zt: [N*ncap, d] captions (caption j of image i at row i*ncap + j)."""
    n = len(zi)
    sim = zi @ zt.T                                              # [N, N*ncap]
    # image -> text: rank of the best ground-truth caption
    gt = sim.view(n, n, ncap)[torch.arange(n), torch.arange(n)]  # [N, ncap]
    best = gt.max(1).values.unsqueeze(1)
    rank_i2t = (sim > best).sum(1)                               # number of captions scoring higher
    # text -> image: rank of the correct image
    st = sim.T                                                   # [N*ncap, N]
    tgt = torch.arange(n).repeat_interleave(ncap)
    own = st[torch.arange(len(st)), tgt].unsqueeze(1)
    rank_t2i = (st > own).sum(1)
    r = lambda rk, k: (rk < k).float().mean().item() * 100
    return {'i2t_r1': r(rank_i2t, 1), 'i2t_r5': r(rank_i2t, 5), 'i2t_r10': r(rank_i2t, 10),
            't2i_r1': r(rank_t2i, 1), 't2i_r5': r(rank_t2i, 5), 't2i_r10': r(rank_t2i, 10)}


def evaluate(zi, zt, ncap, n_images):
    rows = []
    for s, idx in distill.test_splits(n_images):
        cap_idx = (idx.unsqueeze(1) * ncap + torch.arange(ncap)).reshape(-1)
        rows.append({'split_seed': s, **retrieval_multi(zi[idx], zt[cap_idx], ncap)})
    return {k: {'mean': float(np.mean([r[k] for r in rows])), 'std': float(np.std([r[k] for r in rows]))}
            for k in KEYS}, rows


def show(tag, summ):
    print(f'{tag:34s} ' + '  '.join(f'{k} {summ[k]["mean"]:5.2f}' for k in KEYS), flush=True)


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)

    ev = torch.load(CACHE / 'eval.pt', weights_only=False)
    n = len(ev['coco_ids'])
    vg = torch.load(ROOT / 'results' / 'features_vg_5k.pt', weights_only=False)
    assert [int(i) for i in vg['coco_ids'][:n]] == [int(i) for i in ev['coco_ids']], 'id mismatch'
    first_caps = list(vg['captions'][:n])

    # five captions per image, in annotation-file order (same order as script 18 used for training data)
    ann = json.load(open(ANN))
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    five = [caps[int(i)][:5] for i in ev['coco_ids']]
    assert all(len(c) == 5 for c in five), 'an image has fewer than 5 captions'
    same_first = sum(five[i][0].strip().lower() == first_caps[i].strip().lower() for i in range(n))
    print(f'images {n} | captions {n * 5} | first caption equals the 1-caption protocol caption for {same_first}/{n} images', flush=True)
    flat = [c for cs in five for c in cs]

    results = {'protocol': '5 captions/image, 10 splits x 1000 images (5000 captions), COCO val2014 5K subset',
               'n_images': n, 'models': {}}

    # ---------------- CLIP teacher (own text tower) + CLIP text embeddings for students ----------------
    clip = CLIPModel.from_pretrained(CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(CLIP_ID)
    tower = ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))
    zi_clip = ref.embed_images(tower, ev['images_u8'], device)
    zt_clip = ref.embed_texts(clip, tok, flat, device)                 # [5N, 512]
    print('CLIP embeddings', tuple(zi_clip.shape), tuple(zt_clip.shape), flush=True)

    print('\n--- sanity: 1-caption protocol on CLIP (expect i2t R@1 51.95, t2i R@1 47.86) ---')
    zt_first = zt_clip.view(n, 5, -1)[:, 0]
    s1, _ = evaluate(zi_clip, zt_first, 1, n)
    show('CLIP 1-caption (re-computed)', s1)
    ok = abs(s1['i2t_r1']['mean'] - 51.95) < 0.15 and abs(s1['t2i_r1']['mean'] - 47.86) < 0.15
    print('SANITY CHECK', 'PASSED' if ok else 'FAILED  <- do not trust the 5-caption numbers', flush=True)
    results['sanity_clip_1caption'] = {'summary': s1, 'passed': bool(ok)}

    print('\n--- 5-caption protocol ---')
    s5, rows5 = evaluate(zi_clip, zt_clip, 5, n)
    show('CLIP ViT-B/32 (teacher)', s5)
    results['models']['clip'] = {'one_caption': s1, 'five_caption': s5, 'per_split_5cap': rows5}

    # ---------------- students (frozen CLIP text tower) ----------------
    for name in STUDENTS:
        ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
        if not ck.exists() or not js.exists():
            print(f'SKIP {name}: checkpoint or result json missing', flush=True)
            continue
        cfg = json.load(open(js))['config']
        m = distill.Student(cfg['arch'], pretrained=False)
        m.load_state_dict(torch.load(ck, map_location='cpu'))
        m = m.to(device)
        zi = distill.embed(m, ev['images_u8'], device)
        one, _ = evaluate(zi, zt_first, 1, n)
        five_s, rows = evaluate(zi, zt_clip, 5, n)
        show(name, five_s)
        results['models'][name] = {'arch': cfg['arch'], 'losses': cfg['losses'], 'seed': cfg['seed'],
                                   'one_caption': one, 'five_caption': five_s, 'per_split_5cap': rows}
        del m

    # ---------------- TinyCLIP reference (own text tower) ----------------
    tm = CLIPModel.from_pretrained(TINY_ID).eval()
    ttok = AutoTokenizer.from_pretrained(TINY_ID)
    tproc = AutoImageProcessor.from_pretrained(TINY_ID)
    ttower = ref.ImageTower(tm, list(tproc.image_mean), list(tproc.image_std))
    zi_t = ref.embed_images(ttower, ev['images_u8'], device)
    zt_t = ref.embed_texts(tm, ttok, flat, device)
    one, _ = evaluate(zi_t, zt_t.view(n, 5, -1)[:, 0], 1, n)
    five_t, rows = evaluate(zi_t, zt_t, 5, n)
    show('TinyCLIP ViT-8M/16 (zero-shot)', five_t)
    results['models']['tinyclip_8m'] = {'one_caption': one, 'five_caption': five_t, 'per_split_5cap': rows}

    out = DIST / 'fivecap_results.json'
    json.dump(results, open(out, 'w'), indent=2)
    print('\nsaved', out)


if __name__ == '__main__':
    main()
