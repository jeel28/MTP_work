"""
31_eval_cascade_flickr30k.py
----------------------------
Transfer check for the cascade (script 29): does "student shortlists top-K, CLIP re-ranks" still work on Flickr30k,
a dataset the students never saw (they were distilled on COCO only)?

Protocol (same as script 25): Flickr30k Karpathy test, ONE gallery of 1000 images / 5000 captions, no random splits,
so there is no split-to-split spread; the only spread reported is across the 3 seeds of each student.
Frozen CLIP text tower shared by student and teacher. No training. Reuses the cascade functions of script 29.

Sanity checks built in:
  - cascade with K = 1000 must reproduce CLIP-only t2i exactly
  - CLIP-only 5-caption R@1 must match script 25's Flickr30k numbers (i2t ~78.8, t2i ~58.8)

Usage:  HF_HUB_OFFLINE=1 python3 31_eval_cascade_flickr30k.py
Output: results/distill/cascade_flickr30k_results.json, results/distill/CASCADE_FLICKR30K_TABLE.md
"""
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / 'results' / 'distill'


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c29 = load_module('c29', '29_eval_cascade.py')   # cascade functions, KS, GROUPS, distill, ref, CLIP_ID
NCAP, KS, N = c29.NCAP, c29.KS, 1000

tf = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),
])


def run_one(zi_s, zi_c, zt, n):
    """Single 1000-image gallery (no splits). Returns the same metric dict layout as script 29, one row each."""
    tgt = torch.arange(n).repeat_interleave(NCAP)
    sim_s_t, sim_c_t = zt @ zi_s.T, zt @ zi_c.T            # [5N, N]
    out = {'t2i_student': c29.t2i_full(sim_s_t, tgt), 't2i_clip': c29.t2i_full(sim_c_t, tgt)}
    for k in KS:
        out[f't2i_k{k}'] = c29.t2i_cascade(sim_s_t, sim_c_t, tgt, k)
    sim_s_i, sim_c_i = zi_s @ zt.T, zi_c @ zt.T            # [N, 5N]
    out['i2t_student'] = c29.i2t_full(sim_s_i, n)
    out['i2t_clip'] = c29.i2t_full(sim_c_i, n)
    for k in KS:
        out[f'i2t_k{k}'] = c29.i2t_cascade(sim_s_i, sim_c_i, n, k)
    return out


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)

    path = hf_hub_download('AnyModal/flickr30k', 'data/test-00000-of-00001.parquet', repo_type='dataset', local_files_only=True)
    tbl = pq.read_table(path, columns=['image', 'original_alt_text', 'split', 'filename']).to_pylist()
    assert all(r['split'] == 'test' for r in tbl) and len(tbl) == N, 'unexpected split'
    caps = [[c.strip() for c in r['original_alt_text']] for r in tbl]
    assert all(len(c) == NCAP for c in caps)
    u8 = torch.stack([tf(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')) for r in tbl])
    flat = [c for cs in caps for c in cs]
    print(f'images {tuple(u8.shape)} | captions {len(flat)}', flush=True)

    clip = CLIPModel.from_pretrained(c29.CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(c29.CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(c29.CLIP_ID)
    tower = c29.ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))
    zi_c = c29.ref.embed_images(tower, u8, device)
    zt = c29.ref.embed_texts(clip, tok, flat, device)
    print('CLIP embeddings', tuple(zi_c.shape), tuple(zt.shape), flush=True)

    per_group = {}
    for gname, runs in c29.GROUPS.items():
        rows = []
        for name in runs:
            ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
            if not ck.exists() or not js.exists():
                print(f'SKIP {name}', flush=True)
                continue
            cfg = json.load(open(js))['config']
            m = c29.distill.Student(cfg['arch'], pretrained=False)
            m.load_state_dict(torch.load(ck, map_location='cpu'))
            zi_s = c29.distill.embed(m.to(device), u8, device)
            rows.append(run_one(zi_s, zi_c, zt, N))
            r = rows[-1]
            print(f'{name}: t2i student R@1 {r["t2i_student"]["r1"]:.1f} | K=20 cascade R@1 {r["t2i_k20"]["r1"]:.1f} '
                  f'(shortlist recall {r["t2i_k20"]["recall_at_k"]:.1f}) | CLIP {r["t2i_clip"]["r1"]:.1f}', flush=True)
            del m
        per_group[gname] = rows

    any_run = next(r for rows in per_group.values() for r in rows)
    clip_t2i, clip_i2t = any_run['t2i_clip']['r1'], any_run['i2t_clip']['r1']
    ok1 = abs(any_run['t2i_k1000']['r1'] - clip_t2i) < 1e-6
    ok2 = abs(clip_i2t - 78.8) < 0.5 and abs(clip_t2i - 58.8) < 0.5
    print(f'\nSANITY K=1000 cascade == CLIP-only t2i: {"PASSED" if ok1 else "FAILED"}')
    print(f'SANITY CLIP Flickr30k 5-caption R@1 i2t {clip_i2t:.2f} / t2i {clip_t2i:.2f} (expect ~78.8 / ~58.8): '
          f'{"PASSED" if ok2 else "CHECK"}', flush=True)

    eff = json.load(open(DIST / 'efficiency.json'))['models']
    f_clip = eff['CLIP ViT-B/32 (teacher)']['GFLOPs_per_image']
    fl_names = {'MobileNetV3-S': 'MobileNetV3-Small (student)', 'EfficientNet-B0': 'EfficientNet-B0 (student)'}

    def agg(rows, key, metric):
        v = [r[key][metric] for r in rows]
        return float(np.mean(v)), float(np.std(v))

    results = {'protocol': 'Flickr30k Karpathy test, one 1000-image gallery, 5 captions/image; students trained on COCO only',
               'sanity': {'k1000_equals_clip': bool(ok1), 'clip_i2t_r1': clip_i2t, 'clip_t2i_r1': clip_t2i, 'clip_numbers_ok': bool(ok2)},
               'groups': {}}
    lines = ['# Cascade on Flickr30k (transfer; students trained on COCO only) (auto-generated by scripts/31_eval_cascade_flickr30k.py)', '',
             'Flickr30k Karpathy test: ONE gallery of 1000 images / 5000 captions (no splits), 5-caption protocol, mean over 3 seeds '
             '(+- std across seeds only). No training. CLIP re-ranks only the K images the student shortlists.', '',
             f'CLIP-only reference: t2i R@1 {clip_t2i:.1f}, i2t R@1 {clip_i2t:.1f}.', '',
             '## t2i (text -> image)', '',
             '| student | K | shortlist recall@K | cascade R@1 | % of CLIP R@1 | student-only R@1 | GFLOPs vs CLIP-only (N=1000) |',
             '|---|---|---|---|---|---|---|']
    for g, rows in per_group.items():
        if not rows:
            continue
        s_only = agg(rows, 't2i_student', 'r1')[0]
        f_s = eff[fl_names[g]]['GFLOPs_per_image']
        results['groups'][g] = {'n_seeds': len(rows), 't2i_student_only_r1': s_only, 'cascade': {}, 'i2t_cascade': {}}
        for k in KS:
            rec, _ = agg(rows, f't2i_k{k}', 'recall_at_k')
            r1, r1s = agg(rows, f't2i_k{k}', 'r1')
            r5, _ = agg(rows, f't2i_k{k}', 'r5')
            fl = (N * f_s + k * f_clip) / (N * f_clip)
            results['groups'][g]['cascade'][f'k{k}'] = {'recall_at_k': rec, 'r1': r1, 'r1_std_seeds': r1s, 'r5': r5, 'gflops_ratio': fl}
            lines.append(f'| {g} | {k} | {rec:.1f} | {r1:.1f} +- {r1s:.1f} | {100 * r1 / clip_t2i:.0f} | {s_only:.1f} | {fl:.2f}x |')
    lines += ['', '## i2t (image -> text): accuracy only, no image-encoder saving', '',
              '| student | K | cascade R@1 | % of CLIP R@1 | student-only R@1 |', '|---|---|---|---|---|']
    for g, rows in per_group.items():
        if not rows:
            continue
        s_only = agg(rows, 'i2t_student', 'r1')[0]
        results['groups'][g]['i2t_student_only_r1'] = s_only
        for k in KS:
            r1, r1s = agg(rows, f'i2t_k{k}', 'r1')
            results['groups'][g]['i2t_cascade'][f'k{k}'] = {'r1': r1, 'r1_std_seeds': r1s}
            lines.append(f'| {g} | {k} | {r1:.1f} +- {r1s:.1f} | {100 * r1 / clip_i2t:.0f} | {s_only:.1f} |')
    lines += ['', 'Caveats: single 1000-image gallery (no split averaging); best-case cost model (gallery CLIP embeddings not '
              'precomputed); GFLOPs exclude the shared text tower; i2t has no image-encoder saving.']
    (DIST / 'CASCADE_FLICKR30K_TABLE.md').write_text('\n'.join(lines) + '\n')
    json.dump(results, open(DIST / 'cascade_flickr30k_results.json', 'w'), indent=2)
    print('\n' + '\n'.join(lines))
    print('\nsaved', DIST / 'cascade_flickr30k_results.json', 'and', DIST / 'CASCADE_FLICKR30K_TABLE.md')


if __name__ == '__main__':
    main()
