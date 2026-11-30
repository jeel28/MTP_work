#!/usr/bin/env python3
"""
Script 16: Do graphs help WEAK backbones? (option 3)

Frozen ImageNet-pretrained MobileNetV3-Small / EfficientNet-B0 features (script 14)
+ Visual Genome scene-graph knowledge base (script 12), same 5000 images, same
splits/seeds/protocol as scripts 13 and 15.

The image head is an MLP; graph variants concatenate a graph vector to the
backbone feature before it. Variants (per backbone):

  baseline_head          MLP head on backbone feature only
  baseline_mlp           same input size, graph vector = zeros   (capacity control)
  graph_random           random KB graphs                        (extra-input control)
  graph_flat             retrieved graph-text CLIP embedding, no structure
  graph_retrieved        retrieved graphs + triple encoder; retrieval uses a light
                         ridge map backbone-feature -> graph-text space (no CLIP needed)
  graph_retrieved_clip   same, but retrieval uses CLIP image embeddings (needs CLIP at inference)
  graph_oracle           the image's OWN graph (privileged upper bound, not a valid method)

Output: results/graph_test_weak_backbones_5k.json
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
OUT = ROOT / 'results' / 'graph_test_weak_backbones_5k.json'


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s11 = load('s11', '11_graph_test_pretrained.py')
s13 = load('s13', '13_graph_test_vg.py')

GRAPH_VARIANTS = ('graph_random', 'graph_retrieved', 'graph_retrieved_clip', 'graph_oracle')


class Model(nn.Module):
    def __init__(self, variant, in_dim, phrase_table, dim=512, hidden=1024, gdim=256, dropout=0.1):
        super().__init__()
        self.variant, self.gdim = variant, gdim
        self.uses_graph_input = variant != 'baseline_head'
        self.img = nn.Sequential(nn.Linear(in_dim + (gdim if self.uses_graph_input else 0), hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.txt = nn.Linear(dim, dim)
        nn.init.eye_(self.txt.weight)
        nn.init.zeros_(self.txt.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        if variant in GRAPH_VARIANTS:
            self.graph_enc = s13.TripleGraphEncoder(phrase_table, dim, gdim, dropout)
        if variant == 'graph_flat':
            self.flat = nn.Linear(dim, gdim)

    def graph_vector(self, x, g):
        if self.variant == 'baseline_mlp':
            return torch.zeros(x.size(0), self.gdim, device=x.device)
        if self.variant == 'graph_flat':
            return self.flat((g['graph_embeds'] * g['weights'].unsqueeze(-1)).sum(1))
        return self.graph_enc(g)

    def encode_image(self, x, g=None):
        if self.uses_graph_input:
            x = torch.cat([x, self.graph_vector(x, g)], dim=-1)
        return F.normalize(self.img(x), dim=-1)

    def encode_text(self, t):
        return F.normalize(self.txt(t), dim=-1)


def ridge_retrieval(feats, vg, train_idx, topk, lam=100.0):
    """Light retriever: ridge map backbone feature -> CLIP graph-text embedding of the image's own graph,
    fitted on TRAIN images only; retrieval is over KB graphs (own graphs are never retrievable)."""
    num_kb = vg['num_kb']
    X = torch.cat([feats, torch.ones(len(feats), 1)], dim=1)
    Y = vg['graph_embeds'][num_kb:]                                  # own-graph embedding of each eval image
    Xt, Yt = X[train_idx], Y[train_idx]
    W = torch.linalg.solve(Xt.T @ Xt + lam * torch.eye(X.size(1)), Xt.T @ Yt)
    pred = F.normalize(X @ W, dim=-1)
    return (pred @ vg['graph_embeds'][:num_kb].T).topk(topk, dim=1), pred


def run_variant(variant, seed, feats, vg, topk_sets, split, args):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    txt = vg['caption_embeds']
    train_idx, val_idx, test_idx = split
    topk_sim, topk_idx = topk_sets['clip'] if variant == 'graph_retrieved_clip' else topk_sets['ridge']
    graph_fn = s13.make_graph_fn(variant if variant != 'graph_retrieved_clip' else 'graph_retrieved', vg, topk_idx, topk_sim, rng)
    model = Model(variant, feats.size(1), vg['phrase_embeds'])

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(train_idx) / args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / steps)))

    best, state, best_ep = -1, None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            if len(b) < 8:
                continue
            loss = s11.contrastive_loss(model.encode_image(feats[b], graph_fn(b)), model.encode_text(txt[b]),
                                        model.logit_scale.exp().clamp(max=100))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        v = s11.score(s11.evaluate(model, feats, txt, val_idx, graph_fn))
        if v > best:
            best, state, best_ep = v, copy.deepcopy(model.state_dict()), ep
    model.load_state_dict(state)
    res = s11.evaluate(model, feats, txt, test_idx, graph_fn)
    res.update(best_epoch=best_ep, train_seconds=time.time() - t0)
    return model, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--topk', type=int, default=5)
    ap.add_argument('--backbones', type=str, default='mobilenet_v3_small,efficientnet_b0')
    ap.add_argument('--out', type=str, default=str(OUT))
    args = ap.parse_args()

    vg = torch.load(ROOT / 'results' / 'features_vg_5k.pt', weights_only=False)
    bb = torch.load(ROOT / 'results' / 'features_backbones_5k.pt', weights_only=False)
    assert bb['coco_ids'] == vg['coco_ids']
    n, num_kb = vg['image_embeds'].size(0), vg['num_kb']
    clip_topk = (vg['image_embeds'] @ vg['graph_embeds'][:num_kb].T).topk(args.topk, dim=1)

    variants = ['baseline_head', 'baseline_mlp', 'graph_random', 'graph_flat', 'graph_retrieved', 'graph_retrieved_clip', 'graph_oracle']
    keys = ('i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10')
    all_out = {}

    for name in args.backbones.split(','):
        raw = bb['features'][name]
        feats = (raw - raw.mean(0)) / raw.std(0).clamp(min=1e-6)
        results = {v: [] for v in variants}
        retr_quality = {'ridge': [], 'clip': [], 'random': []}
        costs = {}
        for seed in range(args.seeds):
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
            split = (perm[:3600], perm[3600:4000], perm[4000:])
            (rs_sim, rs_idx), _ = ridge_retrieval(feats, vg, split[0], args.topk)
            topk_sets = {'ridge': (rs_sim, rs_idx), 'clip': clip_topk}

            own = vg['graph_embeds'][num_kb:][split[2]]                # retrieval quality on test images
            for tag, idx in (('ridge', rs_idx), ('clip', clip_topk[1])):
                retr_quality[tag].append(float((vg['graph_embeds'][idx[split[2], 0]] * own).sum(-1).mean()))
            rnd = torch.randint(0, num_kb, (len(split[2]),))
            retr_quality['random'].append(float((vg['graph_embeds'][rnd] * own).sum(-1).mean()))

            for v in variants:
                model, res = run_variant(v, seed, feats, vg, topk_sets, split, args)
                results[v].append(res)
                costs[v] = {'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad)}
                print(f"{name} seed {seed} {v:21s} i2t R@1 {res['i2t_r1']:.2f}  R@5 {res['i2t_r5']:.2f}  t2i R@1 {res['t2i_r1']:.2f}", flush=True)

        summary = {v: {k: {'mean': float(np.mean([r[k] for r in runs])), 'std': float(np.std([r[k] for r in runs]))} for k in keys}
                   for v, runs in results.items()}

        def paired(a, b, key):
            d = np.array([x[key] - y[key] for x, y in zip(results[a], results[b])])
            return {'mean_diff': float(d.mean()), 'std': float(d.std()), 'wins': int((d > 0).sum()), 'n': len(d)}

        pairs = [('graph_retrieved', 'baseline_head'), ('graph_retrieved', 'baseline_mlp'), ('graph_retrieved', 'graph_random'),
                 ('graph_retrieved', 'graph_flat'), ('graph_retrieved_clip', 'baseline_mlp'), ('graph_oracle', 'baseline_mlp')]
        comps = {f'{a}_vs_{b}': {k: paired(a, b, k) for k in ('i2t_r1', 't2i_r1', 'i2t_r5')} for a, b in pairs}
        all_out[name] = {'summary': summary, 'paired_comparisons': comps, 'costs': costs, 'per_seed': results,
                         'retrieval_quality_cosine_to_own_graph': {k: float(np.mean(v)) for k, v in retr_quality.items()}}

        print("\n" + "=" * 80 + f"\n{name}")
        print(f"{'variant':22s} {'i2t R@1':>13s} {'i2t R@5':>13s} {'t2i R@1':>13s}")
        for v, s in summary.items():
            print(f"{v:22s} {s['i2t_r1']['mean']:6.2f}±{s['i2t_r1']['std']:4.2f} {s['i2t_r5']['mean']:6.2f}±{s['i2t_r5']['std']:4.2f} "
                  f"{s['t2i_r1']['mean']:6.2f}±{s['t2i_r1']['std']:4.2f}")
        print("Paired differences (i2t R@1):")
        for k, v in comps.items():
            c = v['i2t_r1']
            print(f"  {k:40s} {c['mean_diff']:+.2f} ± {c['std']:.2f}  wins {c['wins']}/{c['n']}")
        print("Retrieval quality (cosine of top-1 retrieved graph to own graph):", all_out[name]['retrieval_quality_cosine_to_own_graph'], flush=True)

        json.dump({'config': vars(args), 'results': all_out}, open(args.out, 'w'), indent=2)
    print(f"\nSaved {args.out}")


if __name__ == '__main__':
    main()
