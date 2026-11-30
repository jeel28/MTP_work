#!/usr/bin/env python3
"""
Script 11: 5K graph test on frozen pretrained CLIP features

QUESTION: does adding retrieved knowledge graphs improve image->caption retrieval
on 5K COCO images?  (Gate for the 82K run.)

All variants share the same frozen CLIP ViT-B/32 features (script 10), the same
splits, loss and optimiser. Only what is fused into the image embedding differs:

  zero_shot        raw CLIP, nothing trained (reference)
  baseline_head    trainable linear heads only
  baseline_mlp     + fusion MLP with NO graph input   (capacity control)
  graph_random     + fusion MLP fed RANDOM KB graphs  (is it just extra input?)
  graph_flat       + fusion MLP fed mean retrieved caption embedding (no structure)
  graph_retrieved  + fusion MLP fed retrieved graphs encoded with node + edge message passing

Graphs help only if graph_retrieved beats baseline_mlp AND graph_random across seeds.
Per seed: new 3600/400/1000 train/val/test split and new init. Best epoch picked on val.

Output: results/graph_test_5k.json (accuracy, params, FLOPs, latency per variant)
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

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / 'results' / 'features_5k.pt'
OUT = ROOT / 'results' / 'graph_test_5k.json'

# Approximate frozen CLIP ViT-B/32 costs (shared by every variant)
CLIP_IMAGE_GFLOPS = 4.4
CLIP_TEXT_GFLOPS = 2.9


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

class GraphEncoder(nn.Module):
    """Node MLP + one round of edge message passing, similarity-weighted over k graphs."""

    def __init__(self, dim=512, hidden=256, dropout=0.1):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.msg = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden)

    def forward(self, nodes, mask, adj, weights):
        # nodes [B,k,N,D] mask [B,k,N] adj [B,k,N,N] weights [B,k]
        h = self.node(nodes)
        deg = adj.sum(-1, keepdim=True).clamp(min=1)
        h = h + F.relu(self.msg((adj @ h) / deg))
        m = mask.unsqueeze(-1).float()
        g = (h * m).sum(2) / m.sum(2).clamp(min=1)            # [B,k,H]
        g = self.out(g)
        return (g * weights.unsqueeze(-1)).sum(1)              # [B,H]


class Model(nn.Module):
    def __init__(self, variant, dim=512, hidden=256, dropout=0.1):
        super().__init__()
        self.variant = variant
        self.img_proj = nn.Linear(dim, dim)
        self.txt_proj = nn.Linear(dim, dim)
        for p in (self.img_proj, self.txt_proj):
            nn.init.eye_(p.weight)
            nn.init.zeros_(p.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.hidden = hidden

        self.uses_fusion = variant != 'baseline_head'
        if self.uses_fusion:
            self.fusion = nn.Sequential(nn.Linear(dim + hidden, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
            nn.init.zeros_(self.fusion[-1].weight)              # starts identical to baseline_head
            nn.init.zeros_(self.fusion[-1].bias)
        if variant in ('graph_random', 'graph_retrieved'):
            self.graph_enc = GraphEncoder(dim, hidden, dropout)
        if variant == 'graph_flat':
            self.flat = nn.Linear(dim, hidden)

    def graph_vector(self, x, g):
        v = self.variant
        if v == 'baseline_mlp':
            return torch.zeros(x.size(0), self.hidden, device=x.device)
        if v == 'graph_flat':
            return self.flat(g['graph_embeds'].mean(1))
        return self.graph_enc(g['nodes'], g['mask'], g['adj'], g['weights'])

    def encode_image(self, x, g=None):
        z = self.img_proj(x)
        if self.uses_fusion:
            z = z + self.fusion(torch.cat([x, self.graph_vector(x, g)], dim=-1))
        return F.normalize(z, dim=-1)

    def encode_text(self, t):
        return F.normalize(self.txt_proj(t), dim=-1)


def contrastive_loss(zi, zt, scale):
    logits = scale * zi @ zt.T
    y = torch.arange(zi.size(0))
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------

def gather_graphs(idx, topk_idx, topk_sim, kb, random_graphs, rng):
    """Build the graph batch for sample indices idx."""
    if random_graphs:
        sel = torch.from_numpy(rng.integers(0, kb['node_embeds'].size(0), size=(len(idx), topk_idx.size(1))))
        w = torch.full(sel.shape, 1.0 / sel.size(1))
    else:
        sel = topk_idx[idx]
        w = F.softmax(topk_sim[idx] / 0.05, dim=-1)
    return {
        'nodes': kb['node_embeds'][sel], 'mask': kb['node_mask'][sel], 'adj': kb['adjacency'][sel],
        'graph_embeds': kb['graph_embeds'][sel], 'weights': w,
    }


@torch.no_grad()
def evaluate(model, img, txt, idx, graph_fn):
    model.eval()
    zi = model.encode_image(img[idx], graph_fn(idx))
    zt = model.encode_text(txt[idx])
    sim = zi @ zt.T
    n = len(idx)
    tgt = torch.arange(n)
    i2t = sim.argsort(dim=1, descending=True)
    t2i = sim.T.argsort(dim=1, descending=True)
    r = lambda order, k: (order[:, :k] == tgt.unsqueeze(1)).any(1).float().mean().item() * 100
    return {'i2t_r1': r(i2t, 1), 'i2t_r5': r(i2t, 5), 'i2t_r10': r(i2t, 10),
            't2i_r1': r(t2i, 1), 't2i_r5': r(t2i, 5), 't2i_r10': r(t2i, 10)}


def score(m):
    return m['i2t_r1'] + m['t2i_r1']


def run_variant(variant, seed, data, kb, topk_idx, topk_sim, split, args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    img, txt = data['image_embeds'], data['caption_embeds']
    train_idx, val_idx, test_idx = split
    model = Model(variant)
    random_graphs = variant == 'graph_random'
    graph_fn = lambda idx: gather_graphs(idx, topk_idx, topk_sim, kb, random_graphs, rng)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(train_idx) / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / steps)))

    best, best_state, best_epoch = -1, None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            if len(b) < 8:
                continue
            zi = model.encode_image(img[b], graph_fn(b))
            zt = model.encode_text(txt[b])
            loss = contrastive_loss(zi, zt, model.logit_scale.exp().clamp(max=100))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        val = score(evaluate(model, img, txt, val_idx, graph_fn))
        if val > best:
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), ep
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    test = evaluate(model, img, txt, test_idx, graph_fn)
    test['best_epoch'] = best_epoch
    test['train_seconds'] = train_time
    return model, test


def zero_shot(data, test_idx):
    zi, zt = data['image_embeds'][test_idx], data['caption_embeds'][test_idx]
    sim = zi @ zt.T
    tgt = torch.arange(len(test_idx))
    i2t = sim.argsort(1, descending=True)
    t2i = sim.T.argsort(1, descending=True)
    r = lambda o, k: (o[:, :k] == tgt.unsqueeze(1)).any(1).float().mean().item() * 100
    return {'i2t_r1': r(i2t, 1), 'i2t_r5': r(i2t, 5), 'i2t_r10': r(i2t, 10),
            't2i_r1': r(t2i, 1), 't2i_r5': r(t2i, 5), 't2i_r10': r(t2i, 10)}


# ----------------------------------------------------------------------------
# Cost accounting
# ----------------------------------------------------------------------------

def cost(variant, model, kb, k):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head_params = sum(p.numel() for p in model.img_proj.parameters()) + sum(p.numel() for p in model.txt_proj.parameters())
    added_params = trainable - head_params - 1
    n = kb['node_embeds'].size(1)
    flops = 2 * 512 * 512 * 2                                   # image + text heads
    if model.uses_fusion:
        flops += 2 * (512 + 256) * 512 + 2 * 512 * 512
    if variant in ('graph_random', 'graph_retrieved'):
        flops += k * n * 2 * (512 * 256 + 256 * 256) + k * n * 2 * 256 * 256 + k * 2 * 256 * 256
    if variant == 'graph_flat':
        flops += 2 * 512 * 256
    if variant in ('graph_flat', 'graph_retrieved'):
        flops += 2 * 512 * kb['node_embeds'].size(0)             # retrieval over the KB
    return {'trainable_params': trainable, 'added_params_vs_head': added_params, 'head_and_graph_flops_per_sample': flops,
            'total_gflops_per_sample': CLIP_IMAGE_GFLOPS + CLIP_TEXT_GFLOPS + flops / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--out', type=str, default=str(OUT))
    args = ap.parse_args()

    data = torch.load(FEATURES, weights_only=False)
    kb = data
    n = data['image_embeds'].size(0)

    sim = data['image_embeds'] @ kb['graph_embeds'].T
    topk_sim, topk_idx = sim.topk(args.topk, dim=1)

    variants = ['baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved']
    results = {'zero_shot': [], **{v: [] for v in variants}}
    costs = {}
    for seed in range(args.seeds):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g)
        split = (perm[:3600], perm[3600:4000], perm[4000:])
        results['zero_shot'].append(zero_shot(data, split[2]))
        for v in variants:
            model, res = run_variant(v, seed, data, kb, topk_idx, topk_sim, split, args)
            results[v].append(res)
            costs[v] = cost(v, model, kb, args.topk)
            print(f"seed {seed} {v:16s} i2t R@1 {res['i2t_r1']:.2f}  R@5 {res['i2t_r5']:.2f}  "
                  f"t2i R@1 {res['t2i_r1']:.2f}  (best ep {res['best_epoch']})", flush=True)

    summary = {}
    for v, runs in results.items():
        summary[v] = {k: {'mean': float(np.mean([r[k] for r in runs])), 'std': float(np.std([r[k] for r in runs]))}
                      for k in ('i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10')}

    def paired(a, b, key='i2t_r1'):
        d = np.array([x[key] - y[key] for x, y in zip(results[a], results[b])])
        return {'mean_diff': float(d.mean()), 'std': float(d.std()), 'wins': int((d > 0).sum()), 'n': len(d)}

    comparisons = {f'{a}_vs_{b}': {key: paired(a, b, key) for key in ('i2t_r1', 't2i_r1', 'i2t_r5')}
                   for a, b in [('graph_retrieved', 'baseline_head'), ('graph_retrieved', 'baseline_mlp'),
                                ('graph_retrieved', 'graph_random'), ('graph_retrieved', 'graph_flat')]}

    out = {'config': vars(args), 'num_images': n, 'test_size_per_seed': 1000, 'summary': summary,
           'paired_comparisons': comparisons, 'costs': costs, 'per_seed': results,
           'frozen_backbone': {'model': data['model_name'], 'image_gflops': CLIP_IMAGE_GFLOPS, 'text_gflops': CLIP_TEXT_GFLOPS}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)

    print("\n" + "=" * 78)
    print(f"{'variant':18s} {'i2t R@1':>14s} {'i2t R@5':>14s} {'t2i R@1':>14s}   added params")
    for v, s in summary.items():
        ap_ = costs.get(v, {}).get('added_params_vs_head', 0)
        print(f"{v:18s} {s['i2t_r1']['mean']:7.2f}±{s['i2t_r1']['std']:4.2f} {s['i2t_r5']['mean']:7.2f}±{s['i2t_r5']['std']:4.2f} "
              f"{s['t2i_r1']['mean']:7.2f}±{s['t2i_r1']['std']:4.2f}   {ap_:,}")
    print("\nPaired differences (i2t R@1, graph_retrieved minus X):")
    for k, v in comparisons.items():
        c = v['i2t_r1']
        print(f"  {k:36s} {c['mean_diff']:+.2f} ± {c['std']:.2f}  wins {c['wins']}/{c['n']}")
    print(f"\nSaved {args.out}")


if __name__ == '__main__':
    main()
