#!/usr/bin/env python3
"""
Script 13: 5K graph test with RICH graphs (Visual Genome scene graphs)

Same protocol as script 11 (frozen CLIP ViT-B/32, 10 seeds, 3600/400/1000 split,
best epoch on val), but the knowledge base holds Visual Genome scene graphs of
OTHER images (objects + labelled relations) and the graph encoder reads full
(subject, predicate, object) triples.

Variants
  zero_shot        raw CLIP
  baseline_head    linear heads only
  baseline_mlp     fusion MLP, no graph            (capacity control)
  graph_random     fusion MLP + random KB graphs   (extra-input control)
  graph_flat       fusion MLP + mean CLIP embedding of retrieved graph text (no structure)
  graph_retrieved  fusion MLP + retrieved graphs, triple encoder (the real test)
  graph_oracle     fusion MLP + the image's OWN scene graph (privileged upper bound, not a valid method)

Graphs help only if graph_retrieved beats baseline_mlp AND graph_random.
graph_oracle tells us whether graph information could help at all if retrieval were perfect.

Output: results/graph_test_vg_5k.json
"""

import argparse
import copy
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / 'results' / 'features_vg_5k.pt'
OUT = ROOT / 'results' / 'graph_test_vg_5k.json'

_spec = importlib.util.spec_from_file_location('s11', ROOT / 'scripts' / '11_graph_test_pretrained.py')
s11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s11)


class TripleGraphEncoder(nn.Module):
    """Encodes (subject, predicate, object) triples + nodes; similarity-weighted over k graphs."""

    def __init__(self, phrase_table, dim=512, hidden=256, dropout=0.1):
        super().__init__()
        self.register_buffer('table', phrase_table)
        self.node = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.pred = nn.Linear(dim, hidden)
        self.edge = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.out = nn.Linear(hidden * 2, hidden)

    def forward(self, g):
        nid, es, ed, ep, w = g['node_ids'], g['edge_src'], g['edge_dst'], g['edge_pred'], g['weights']
        nmask, emask = (nid >= 0).unsqueeze(-1).float(), (ep >= 0).unsqueeze(-1).float()
        h = self.node(self.table[nid.clamp(min=0)])                                 # [B,k,N,H]
        H = h.size(-1)
        hs = torch.gather(h, 2, es.unsqueeze(-1).expand(-1, -1, -1, H))
        hd = torch.gather(h, 2, ed.unsqueeze(-1).expand(-1, -1, -1, H))
        p = self.pred(self.table[ep.clamp(min=0)])
        e = self.edge(torch.cat([hs, p, hd], dim=-1))                               # [B,k,E,H]
        nodes_pool = (h * nmask).sum(2) / nmask.sum(2).clamp(min=1)
        edges_pool = (e * emask).sum(2) / emask.sum(2).clamp(min=1)
        gv = self.out(torch.cat([nodes_pool, edges_pool], dim=-1))                  # [B,k,H]
        return (gv * w.unsqueeze(-1)).sum(1)


class Model(nn.Module):
    def __init__(self, variant, phrase_table, dim=512, hidden=256, dropout=0.1):
        super().__init__()
        self.variant, self.hidden = variant, hidden
        self.img_proj, self.txt_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
        for p in (self.img_proj, self.txt_proj):
            nn.init.eye_(p.weight)
            nn.init.zeros_(p.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        self.uses_fusion = variant != 'baseline_head'
        if self.uses_fusion:
            self.fusion = nn.Sequential(nn.Linear(dim + hidden, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim))
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)
        if variant in ('graph_random', 'graph_retrieved', 'graph_oracle'):
            self.graph_enc = TripleGraphEncoder(phrase_table, dim, hidden, dropout)
        if variant == 'graph_flat':
            self.flat = nn.Linear(dim, hidden)

    def graph_vector(self, x, g):
        if self.variant == 'baseline_mlp':
            return torch.zeros(x.size(0), self.hidden, device=x.device)
        if self.variant == 'graph_flat':
            return self.flat((g['graph_embeds'] * g['weights'].unsqueeze(-1)).sum(1))
        return self.graph_enc(g)

    def encode_image(self, x, g=None):
        z = self.img_proj(x)
        if self.uses_fusion:
            z = z + self.fusion(torch.cat([x, self.graph_vector(x, g)], dim=-1))
        return F.normalize(z, dim=-1)

    def encode_text(self, t):
        return F.normalize(self.txt_proj(t), dim=-1)


def make_graph_fn(variant, data, topk_idx, topk_sim, rng):
    num_kb = data['num_kb']

    def build(rows, w):
        return {'node_ids': data['node_ids'][rows], 'edge_src': data['edge_src'][rows], 'edge_dst': data['edge_dst'][rows],
                'edge_pred': data['edge_pred'][rows], 'graph_embeds': data['graph_embeds'][rows], 'weights': w}

    def fn(idx):
        if variant == 'graph_random':
            rows = torch.from_numpy(rng.integers(0, num_kb, size=(len(idx), topk_idx.size(1))))
            return build(rows, torch.full(rows.shape, 1.0 / rows.size(1)))
        if variant == 'graph_oracle':
            rows = (num_kb + idx).unsqueeze(1)
            return build(rows, torch.ones(rows.shape))
        return build(topk_idx[idx], F.softmax(topk_sim[idx] / 0.05, dim=-1))
    return fn


def run_variant(variant, seed, data, topk_idx, topk_sim, split, args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    img, txt = data['image_embeds'], data['caption_embeds']
    train_idx, val_idx, test_idx = split
    model = Model(variant, data['phrase_embeds'])
    graph_fn = make_graph_fn(variant, data, topk_idx, topk_sim, rng)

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
            loss = s11.contrastive_loss(model.encode_image(img[b], graph_fn(b)), model.encode_text(txt[b]),
                                        model.logit_scale.exp().clamp(max=100))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        val = s11.score(s11.evaluate(model, img, txt, val_idx, graph_fn))
        if val > best:
            best, best_state, best_epoch = val, copy.deepcopy(model.state_dict()), ep
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    test = s11.evaluate(model, img, txt, test_idx, graph_fn)
    test.update(best_epoch=best_epoch, train_seconds=train_time)
    return model, test


def cost(variant, model, num_kb, k, N=20, E=20, H=256):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for m in (model.img_proj, model.txt_proj) for p in m.parameters())
    flops = 2 * 512 * 512 * 2
    if model.uses_fusion:
        flops += 2 * (512 + H) * 512 + 2 * 512 * 512
    kk = 1 if variant == 'graph_oracle' else k
    if variant in ('graph_random', 'graph_retrieved', 'graph_oracle'):
        flops += kk * (N * 2 * (512 * H + H * H) + E * (2 * 512 * H + 2 * 3 * H * H + 2 * H * H) + 2 * 2 * H * H)
    if variant == 'graph_flat':
        flops += 2 * 512 * H
    if variant in ('graph_flat', 'graph_retrieved'):
        flops += 2 * 512 * num_kb
    return {'trainable_params': trainable, 'added_params_vs_head': trainable - head - 1,
            'head_and_graph_flops_per_sample': flops,
            'total_gflops_per_sample': s11.CLIP_IMAGE_GFLOPS + s11.CLIP_TEXT_GFLOPS + flops / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--out', type=str, default=str(OUT))
    args = ap.parse_args()

    data = torch.load(FEATURES, weights_only=False)
    n, num_kb = data['image_embeds'].size(0), data['num_kb']

    # Retrieval only over KB rows; the eval images' own graphs (rows >= num_kb) are never retrievable
    sim = data['image_embeds'] @ data['graph_embeds'][:num_kb].T
    topk_sim, topk_idx = sim.topk(args.topk, dim=1)

    variants = ['baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved', 'graph_oracle']
    results = {'zero_shot': [], **{v: [] for v in variants}}
    costs = {}
    for seed in range(args.seeds):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        split = (perm[:3600], perm[3600:4000], perm[4000:])
        results['zero_shot'].append(s11.zero_shot(data, split[2]))
        for v in variants:
            model, res = run_variant(v, seed, data, topk_idx, topk_sim, split, args)
            results[v].append(res)
            costs[v] = cost(v, model, num_kb, args.topk)
            print(f"seed {seed} {v:16s} i2t R@1 {res['i2t_r1']:.2f}  R@5 {res['i2t_r5']:.2f}  "
                  f"t2i R@1 {res['t2i_r1']:.2f}  (best ep {res['best_epoch']})", flush=True)

    keys = ('i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10')
    summary = {v: {k: {'mean': float(np.mean([r[k] for r in runs])), 'std': float(np.std([r[k] for r in runs]))} for k in keys}
               for v, runs in results.items()}

    def paired(a, b, key):
        d = np.array([x[key] - y[key] for x, y in zip(results[a], results[b])])
        return {'mean_diff': float(d.mean()), 'std': float(d.std()), 'wins': int((d > 0).sum()), 'n': len(d)}

    pairs = [('graph_retrieved', 'baseline_head'), ('graph_retrieved', 'baseline_mlp'), ('graph_retrieved', 'graph_random'),
             ('graph_retrieved', 'graph_flat'), ('graph_oracle', 'baseline_mlp')]
    comparisons = {f'{a}_vs_{b}': {k: paired(a, b, k) for k in ('i2t_r1', 't2i_r1', 'i2t_r5')} for a, b in pairs}

    out = {'config': vars(args), 'num_images': n, 'num_kb_graphs': num_kb, 'test_size_per_seed': 1000, 'summary': summary,
           'paired_comparisons': comparisons, 'costs': costs, 'per_seed': results,
           'frozen_backbone': {'model': data['model_name'], 'image_gflops': s11.CLIP_IMAGE_GFLOPS, 'text_gflops': s11.CLIP_TEXT_GFLOPS}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)

    print("\n" + "=" * 78)
    print(f"{'variant':18s} {'i2t R@1':>14s} {'i2t R@5':>14s} {'t2i R@1':>14s}   added params")
    for v, s in summary.items():
        print(f"{v:18s} {s['i2t_r1']['mean']:7.2f}±{s['i2t_r1']['std']:4.2f} {s['i2t_r5']['mean']:7.2f}±{s['i2t_r5']['std']:4.2f} "
              f"{s['t2i_r1']['mean']:7.2f}±{s['t2i_r1']['std']:4.2f}   {costs.get(v, {}).get('added_params_vs_head', 0):,}")
    print("\nPaired differences (i2t R@1):")
    for k, v in comparisons.items():
        c = v['i2t_r1']
        print(f"  {k:38s} {c['mean_diff']:+.2f} ± {c['std']:.2f}  wins {c['wins']}/{c['n']}")
    print(f"\nSaved {args.out}")


if __name__ == '__main__':
    main()
