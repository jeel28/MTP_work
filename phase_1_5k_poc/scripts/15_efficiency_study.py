#!/usr/bin/env python3
"""
Script 15: Efficiency study - frozen backbones + trained head on the VG 5K set

Compares image backbones on the same 5000 images, same splits, same text tower
(frozen CLIP text features + trainable linear head), same MLP image head:

  clip_vit_b32         87.8M params backbone
  efficientnet_b0      4.0M
  mobilenet_v3_small   0.9M

Reports 1000-way image<->caption retrieval (10 seeds) next to params, FLOPs and
latency from script 14. Also reports zero-shot CLIP as a reference.

Output: results/efficiency_study_5k.json
"""

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'efficiency_study_5k.json'

_spec = importlib.util.spec_from_file_location('s11', ROOT / 'scripts' / '11_graph_test_pretrained.py')
s11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s11)


class Head(nn.Module):
    def __init__(self, in_dim, dim=512, hidden=1024, dropout=0.1):
        super().__init__()
        self.img = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.txt = nn.Linear(dim, dim)
        nn.init.eye_(self.txt.weight)
        nn.init.zeros_(self.txt.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_image(self, x, g=None):
        return F.normalize(self.img(x), dim=-1)

    def encode_text(self, t):
        return F.normalize(self.txt(t), dim=-1)


def run(feats, txt, split, seed, args):
    torch.manual_seed(seed)
    train_idx, val_idx, test_idx = split
    model = Head(feats.size(1))
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(train_idx) / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    none = lambda idx: None
    best, state, best_ep = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            if len(b) < 8:
                continue
            loss = s11.contrastive_loss(model.encode_image(feats[b]), model.encode_text(txt[b]), model.logit_scale.exp().clamp(max=100))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        v = s11.score(s11.evaluate(model, feats, txt, val_idx, none))
        if v > best:
            best, state, best_ep = v, copy.deepcopy(model.state_dict()), ep
    model.load_state_dict(state)
    res = s11.evaluate(model, feats, txt, test_idx, none)
    res['best_epoch'] = best_ep
    return model, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--out', type=str, default=str(OUT))
    args = ap.parse_args()

    vg = torch.load(ROOT / 'results' / 'features_vg_5k.pt', weights_only=False)
    bb = torch.load(ROOT / 'results' / 'features_backbones_5k.pt', weights_only=False)
    assert bb['coco_ids'] == vg['coco_ids']
    costs = json.load(open(ROOT / 'results' / 'backbone_costs.json'))

    txt = vg['caption_embeds']
    feats = {'clip_vit_b32': vg['image_embeds']}
    for k, v in bb['features'].items():
        feats[k] = (v - v.mean(0)) / v.std(0).clamp(min=1e-6)
    n = txt.size(0)

    results = {'clip_zero_shot': [], **{k: [] for k in feats}}
    head_params = {}
    for seed in range(args.seeds):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        split = (perm[:3600], perm[3600:4000], perm[4000:])
        results['clip_zero_shot'].append(s11.zero_shot(vg, split[2]))
        for k, f in feats.items():
            model, res = run(f, txt, split, seed, args)
            results[k].append(res)
            head_params[k] = sum(p.numel() for p in model.parameters())
            print(f"seed {seed} {k:20s} i2t R@1 {res['i2t_r1']:.2f}  R@5 {res['i2t_r5']:.2f}  t2i R@1 {res['t2i_r1']:.2f}", flush=True)

    keys = ('i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10')
    summary = {v: {k: {'mean': float(np.mean([r[k] for r in runs])), 'std': float(np.std([r[k] for r in runs]))} for k in keys}
               for v, runs in results.items()}
    json.dump({'config': vars(args), 'summary': summary, 'backbone_costs': costs, 'head_params': head_params, 'per_seed': results},
              open(args.out, 'w'), indent=2)

    print("\n" + "=" * 100)
    print(f"{'backbone':20s} {'i2t R@1':>13s} {'i2t R@5':>13s} {'t2i R@1':>13s} {'params(M)':>10s} {'GFLOPs':>8s} {'ms/img(mps)':>12s}")
    for k, s in summary.items():
        c = costs.get(k, {})
        print(f"{k:20s} {s['i2t_r1']['mean']:6.2f}±{s['i2t_r1']['std']:4.2f} {s['i2t_r5']['mean']:6.2f}±{s['i2t_r5']['std']:4.2f} "
              f"{s['t2i_r1']['mean']:6.2f}±{s['t2i_r1']['std']:4.2f} "
              f"{c.get('params', 0) / 1e6:10.2f} {c.get('flops_per_image', 0) / 1e9:8.2f} {c.get('latency_ms_per_image_mps_bs32', float('nan')):12.2f}")
    print(f"\nSaved {args.out}")


if __name__ == '__main__':
    main()
