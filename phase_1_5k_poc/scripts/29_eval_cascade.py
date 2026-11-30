"""
29_eval_cascade.py
------------------
Cascade retrieval: a small distilled student shortlists the top-K candidates, then the full CLIP
ViT-B/32 re-ranks ONLY those K candidates. No training: uses the saved student checkpoints.

Protocol (same as script 24): COCO val2014 5K subset, 10 random 1000-image splits (distill.test_splits),
5 captions per image (5000 captions per split), frozen CLIP text tower shared by student and teacher.

t2i (text -> image)  [the direction where the cascade saves image-encoder work]
  - gallery: 1000 images, query: one caption
  - student scores all 1000 images (cheap), keeps top-K, CLIP re-scores only those K images
  - cost per query: K CLIP image encodes instead of 1000 (if gallery CLIP embeddings are not precomputed)
i2t (image -> text)  [accuracy only, NO image-encoder saving]
  - the query image needs a CLIP embedding for re-ranking, so CLIP encodes every query image anyway.
    Reported for completeness; do not claim a cost saving here.

Sanity checks built in:
  - cascade with K = 1000 must reproduce CLIP-only t2i exactly
  - CLIP-only 5-caption numbers must be close to script 24's (i2t R@1 ~69.0, t2i R@1 ~48.8)

Cost model (batch-1 CPU, ONNX Runtime, from results/distill/efficiency_onnx_cpu.json):
  CLIP 27.05 ms, EfficientNet-B0 9.92 ms, MobileNetV3-S 2.06 ms per image.
  "one-off query" cost = N*c_student + K*c_clip  vs  N*c_clip  (N = 1000, nothing precomputed).
  If many queries share one gallery, CLIP embeddings of re-ranked images can be cached and the saving shrinks
  towards zero as the cache fills; the table below is the best case for the cascade.

Usage:  python3 29_eval_cascade.py
Output: results/distill/cascade_results.json, results/distill/CASCADE_TABLE.md
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / 'mtp_cache'
DIST = ROOT / 'results' / 'distill'
ANN = ROOT.parent / 'data' / 'coco' / 'annotations' / 'captions_val2014.json'
CLIP_ID = 'openai/clip-vit-base-patch32'
KS = [5, 10, 20, 50, 100, 1000]
GROUPS = {'MobileNetV3-S': ['mb_all_s0', 'mb_all_s1', 'mb_all_s2'],
          'EfficientNet-B0': ['eb0_all_s0', 'eb0_all_s1', 'eb0_all_s2']}
LAT_MS = {'CLIP': 27.05, 'EfficientNet-B0': 9.92, 'MobileNetV3-S': 2.06}
NCAP = 5


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


distill = load_module('distill', '19_distill_train.py')
ref = load_module('ref', '23_eval_reference_model.py')


def pct(x):
    return float(x.float().mean().item() * 100)


def t2i_full(sim_tn, tgt):
    """Plain retrieval from a [Q, N] similarity matrix; returns R@1/5/10 (%)."""
    own = sim_tn[torch.arange(len(tgt)), tgt].unsqueeze(1)
    rank = (sim_tn > own).sum(1)
    return {'r1': pct(rank < 1), 'r5': pct(rank < 5), 'r10': pct(rank < 10)}


def t2i_cascade(sim_s, sim_c, tgt, k):
    """Student shortlists top-k images, CLIP re-ranks them. Target outside the shortlist = miss."""
    idx = sim_s.topk(k, dim=1).indices                              # [Q, k]
    in_list = (idx == tgt.unsqueeze(1)).any(1)                      # shortlist recall@k
    cs = sim_c.gather(1, idx)                                       # CLIP scores of shortlisted images
    own = sim_c[torch.arange(len(tgt)), tgt].unsqueeze(1)
    rank = (cs > own).sum(1)                                        # rank of target among shortlisted
    hit = lambda kk: pct(in_list & (rank < kk))
    return {'recall_at_k': pct(in_list), 'r1': hit(1), 'r5': hit(5), 'r10': hit(10)}


def i2t_cascade(sim_s, sim_c, n, k):
    """sim_*: [N images, N*NCAP captions]. Student shortlists top-k captions, CLIP re-ranks."""
    idx = sim_s.topk(k, dim=1).indices                              # [N, k]
    cs = sim_c.gather(1, idx)
    order = cs.argsort(1, descending=True)
    ranked = idx.gather(1, order)                                   # captions in CLIP-reranked order
    is_gt = (ranked // NCAP) == torch.arange(n).unsqueeze(1)
    hit = lambda kk: pct(is_gt[:, :kk].any(1))
    return {'r1': hit(1), 'r5': hit(5), 'r10': hit(min(10, k))}


def i2t_full(sim, n):
    ranked = sim.argsort(1, descending=True)
    is_gt = (ranked // NCAP) == torch.arange(n).unsqueeze(1)
    return {'r1': pct(is_gt[:, :1].any(1)), 'r5': pct(is_gt[:, :5].any(1)), 'r10': pct(is_gt[:, :10].any(1))}


def eval_model(zi_s, zi_c, zt, n_images):
    """Returns per-split lists of metrics for student-only, CLIP-only and each cascade K."""
    out = {'t2i_student': [], 't2i_clip': [], 'i2t_student': [], 'i2t_clip': [],
           **{f't2i_k{k}': [] for k in KS}, **{f'i2t_k{k}': [] for k in KS}}
    for _, idx in distill.test_splits(n_images):
        n = len(idx)
        cap_idx = (idx.unsqueeze(1) * NCAP + torch.arange(NCAP)).reshape(-1)
        t = zt[cap_idx]                                              # [5N, d]
        tgt = torch.arange(n).repeat_interleave(NCAP)                # caption -> image index within split
        s_img, c_img = zi_s[idx], zi_c[idx]
        sim_s_t2i, sim_c_t2i = t @ s_img.T, t @ c_img.T              # [5N, N]
        out['t2i_student'].append(t2i_full(sim_s_t2i, tgt))
        out['t2i_clip'].append(t2i_full(sim_c_t2i, tgt))
        for k in KS:
            out[f't2i_k{k}'].append(t2i_cascade(sim_s_t2i, sim_c_t2i, tgt, k))
        sim_s_i2t, sim_c_i2t = s_img @ t.T, c_img @ t.T              # [N, 5N]
        out['i2t_student'].append(i2t_full(sim_s_i2t, n))
        out['i2t_clip'].append(i2t_full(sim_c_i2t, n))
        for k in KS:
            out[f'i2t_k{k}'].append(i2t_cascade(sim_s_i2t, sim_c_i2t, n, k))
    return out


def split_mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)
    ev = torch.load(CACHE / 'eval.pt', weights_only=False)
    n = len(ev['coco_ids'])

    ann = json.load(open(ANN))
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    five = [caps[int(i)][:NCAP] for i in ev['coco_ids']]
    assert all(len(c) == NCAP for c in five)
    flat = [c for cs in five for c in cs]

    clip = CLIPModel.from_pretrained(CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(CLIP_ID)
    tower = ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))
    zi_c = ref.embed_images(tower, ev['images_u8'], device)
    zt = ref.embed_texts(clip, tok, flat, device)
    print('CLIP embeddings', tuple(zi_c.shape), tuple(zt.shape), flush=True)

    results = {'protocol': '5 captions/image, 10 splits x 1000 images, COCO val2014 5K subset; student shortlist -> CLIP re-rank',
               'ks': KS, 'latency_ms_batch1_cpu_ort': LAT_MS, 'groups': {}}
    per_group = {}
    for gname, runs in GROUPS.items():
        per_run = []
        for name in runs:
            ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
            if not ck.exists() or not js.exists():
                print(f'SKIP {name}: missing checkpoint/json', flush=True)
                continue
            cfg = json.load(open(js))['config']
            m = distill.Student(cfg['arch'], pretrained=False)
            m.load_state_dict(torch.load(ck, map_location='cpu'))
            m = m.to(device)
            zi_s = distill.embed(m, ev['images_u8'], device)
            per_run.append(eval_model(zi_s, zi_c, zt, n))
            r = per_run[-1]
            print(f'{name}: t2i student R@1 {split_mean(r["t2i_student"], "r1"):.1f} | '
                  f'K=20 cascade R@1 {split_mean(r["t2i_k20"], "r1"):.1f} | CLIP {split_mean(r["t2i_clip"], "r1"):.1f}', flush=True)
            del m
        per_group[gname] = per_run

    # ---- sanity checks ----
    any_run = next(r for runs in per_group.values() for r in runs)
    clip_t2i_r1 = split_mean(any_run['t2i_clip'], 'r1')
    clip_i2t_r1 = split_mean(any_run['i2t_clip'], 'r1')
    full_k = split_mean(any_run['t2i_k1000'], 'r1')
    ok1 = abs(full_k - clip_t2i_r1) < 1e-6
    ok2 = abs(clip_t2i_r1 - 48.8) < 0.3 and abs(clip_i2t_r1 - 69.0) < 0.5
    print(f'\nSANITY K=1000 cascade == CLIP-only t2i: {"PASSED" if ok1 else "FAILED"} ({full_k:.3f} vs {clip_t2i_r1:.3f})')
    print(f'SANITY CLIP 5-caption R@1 i2t {clip_i2t_r1:.2f} / t2i {clip_t2i_r1:.2f} (expect ~69.0 / ~48.8): {"PASSED" if ok2 else "CHECK"}', flush=True)
    results['sanity'] = {'k1000_equals_clip': bool(ok1), 'clip_i2t_r1': clip_i2t_r1, 'clip_t2i_r1': clip_t2i_r1, 'clip_numbers_ok': bool(ok2)}

    # ---- aggregate across seeds (mean of split-means; std across seeds) ----
    def agg(runs, key, metric):
        v = [split_mean(r[key], metric) for r in runs]
        return float(np.mean(v)), float(np.std(v))

    lines = ['# Cascade retrieval: student shortlist -> CLIP re-rank (auto-generated by scripts/29_eval_cascade.py)', '',
             'COCO val2014 5K subset, 10 random 1000-image splits, 5 captions/image, mean over 3 seeds (+- std across seeds). '
             'No training: saved student checkpoints. CLIP re-ranks only the K images the student shortlists.', '',
             f'CLIP-only reference (5-caption): t2i R@1 {clip_t2i_r1:.1f}, i2t R@1 {clip_i2t_r1:.1f}.', '',
             '## t2i (text -> image): where the cascade saves CLIP image-encoder work', '',
             '| student | K | shortlist recall@K | cascade R@1 | cascade R@5 | % of CLIP R@1 | student-only R@1 | '
             'CLIP image encodes / query | one-off query cost vs CLIP-only |',
             '|---|---|---|---|---|---|---|---|---|']
    for gname, runs in per_group.items():
        if not runs:
            continue
        s_only = agg(runs, 't2i_student', 'r1')[0]
        cs, cc, N = LAT_MS[gname], LAT_MS['CLIP'], 1000
        results['groups'][gname] = {'n_seeds': len(runs), 't2i_student_only_r1': s_only, 'cascade': {}}
        for k in KS:
            rec, _ = agg(runs, f't2i_k{k}', 'recall_at_k')
            r1, r1s = agg(runs, f't2i_k{k}', 'r1')
            r5, _ = agg(runs, f't2i_k{k}', 'r5')
            cost = (N * cs + k * cc) / (N * cc)
            results['groups'][gname]['cascade'][f'k{k}'] = {'recall_at_k': rec, 'r1': r1, 'r1_std_seeds': r1s, 'r5': r5,
                                                           'clip_encodes_per_query': k, 'one_off_cost_ratio': cost}
            lines.append(f'| {gname} | {k} | {rec:.1f} | {r1:.1f} +- {r1s:.1f} | {r5:.1f} | {100 * r1 / clip_t2i_r1:.0f} | '
                         f'{s_only:.1f} | {k} / {N} | {cost:.2f}x |')
    lines += ['', '## i2t (image -> text): accuracy only, no image-encoder saving (CLIP must embed every query image)', '',
              f'CLIP-only i2t R@1 {clip_i2t_r1:.1f}.', '',
              '| student | K | cascade R@1 | cascade R@5 | % of CLIP R@1 | student-only R@1 |', '|---|---|---|---|---|---|']
    for gname, runs in per_group.items():
        if not runs:
            continue
        s_only = agg(runs, 'i2t_student', 'r1')[0]
        results['groups'][gname]['i2t_student_only_r1'] = s_only
        results['groups'][gname]['i2t_cascade'] = {}
        for k in KS:
            r1, r1s = agg(runs, f'i2t_k{k}', 'r1')
            r5, _ = agg(runs, f'i2t_k{k}', 'r5')
            results['groups'][gname]['i2t_cascade'][f'k{k}'] = {'r1': r1, 'r1_std_seeds': r1s, 'r5': r5}
            lines.append(f'| {gname} | {k} | {r1:.1f} +- {r1s:.1f} | {r5:.1f} | {100 * r1 / clip_i2t_r1:.0f} | {s_only:.1f} |')
    lines += ['', 'Cost caveat: the one-off cost column assumes nothing is precomputed (N = 1000 images, batch-1 CPU latencies '
              f'{LAT_MS}). With many queries per gallery, re-ranked CLIP embeddings can be cached and the saving shrinks; '
              'if the whole gallery already has CLIP embeddings stored, the student adds nothing for t2i.']
    (DIST / 'CASCADE_TABLE.md').write_text('\n'.join(lines) + '\n')
    json.dump(results, open(DIST / 'cascade_results.json', 'w'), indent=2)
    print('\n' + '\n'.join(lines))
    print('\nsaved', DIST / 'cascade_results.json', 'and', DIST / 'CASCADE_TABLE.md')


if __name__ == '__main__':
    main()
