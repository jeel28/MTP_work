"""
26_eval_scaling.py
------------------
Data-scaling experiment: MobileNetV3-Small, cos+con+sim, trained on the first 5,000 / 10,000 / 20,000 cached COCO
train2014 images (15 epochs each; 3 seeds). Evaluates every checkpoint on
  - COCO val2014 5K subset, 5-caption protocol, 10 random 1K splits (as script 24)
  - Flickr30k Karpathy test, 5-caption protocol, one 1K gallery (as script 25)
and writes a table, a JSON and a plot (accuracy retained vs CLIP against training-set size).

Caveat to state with the result: epochs are fixed at 15, so fewer images also means fewer optimiser steps
(585 / 1170 / 2340 at batch 128).

Usage:  HF_HUB_OFFLINE=1 python3 26_eval_scaling.py
Output: results/distill/scaling_results.json, SCALING_TABLE.md, fig_scaling.png
"""
import importlib.util
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / 'results' / 'distill'
CACHE = Path.home() / 'mtp_cache'
SIZES = [5000, 10000, 20000]
SEEDS = [0, 1, 2]
NAME = lambda n, s: f'mb_all_s{s}' if n == 20000 else f'mb_all_n{n}_s{s}'   # 20K runs already exist


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


five = load_module('five', '24_eval_5caption.py')   # retrieval_multi, evaluate, CLIP_ID, ANN, distill, ref

tf = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                         transforms.CenterCrop(224), transforms.PILToTensor()])


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)

    # CLIP model for text embeddings (students use CLIP's frozen text tower) and CLIP reference numbers
    clip = CLIPModel.from_pretrained(five.CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(five.CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(five.CLIP_ID)
    tower = five.ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))

    # ---- COCO 5K eval images and 5 captions each (same construction as script 24)
    ev = torch.load(CACHE / 'eval.pt', weights_only=False)
    nC = len(ev['coco_ids'])
    ann = json.load(open(five.ANN))
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    flat_c = [c for i in ev['coco_ids'] for c in caps[int(i)][:5]]
    zt_c = five.ref.embed_texts(clip, tok, flat_c, device)
    zi_c_clip = five.ref.embed_images(tower, ev['images_u8'], device)
    coco_clip, _ = five.evaluate(zi_c_clip, zt_c, 5, nC)

    # ---- Flickr30k test (same construction as script 25)
    path = hf_hub_download('AnyModal/flickr30k', 'data/test-00000-of-00001.parquet', repo_type='dataset',
                           local_files_only=True)
    tbl = pq.read_table(path, columns=['image', 'original_alt_text']).to_pylist()
    u8_f = torch.stack([tf(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')) for r in tbl])
    flat_f = [c.strip() for r in tbl for c in r['original_alt_text']]
    nF = len(u8_f)
    zt_f = five.ref.embed_texts(clip, tok, flat_f, device)
    zi_f_clip = five.ref.embed_images(tower, u8_f, device)
    flk_clip = five.retrieval_multi(zi_f_clip, zt_f, 5)
    print(f'CLIP reference: COCO 5cap i2t/t2i R@1 {coco_clip["i2t_r1"]["mean"]:.1f}/{coco_clip["t2i_r1"]["mean"]:.1f} | '
          f'Flickr {flk_clip["i2t_r1"]:.1f}/{flk_clip["t2i_r1"]:.1f}', flush=True)

    res = {'clip': {'coco': {k: v['mean'] for k, v in coco_clip.items()}, 'flickr': flk_clip}, 'runs': {}}
    for n in SIZES:
        for s in SEEDS:
            name = NAME(n, s)
            ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
            if not ck.exists() or not js.exists():
                print(f'SKIP {name}: not finished', flush=True)
                continue
            cfg = json.load(open(js))['config']
            m = five.distill.Student(cfg['arch'], pretrained=False)
            m.load_state_dict(torch.load(ck, map_location='cpu'))
            m = m.to(device)
            zc = five.distill.embed(m, ev['images_u8'], device)
            zf = five.distill.embed(m, u8_f, device)
            c, _ = five.evaluate(zc, zt_c, 5, nC)
            f = five.retrieval_multi(zf, zt_f, 5)
            res['runs'][name] = {'n_train': n, 'seed': s, 'coco': {k: v['mean'] for k, v in c.items()}, 'flickr': f}
            print(f'{name:20s} COCO i2t/t2i R@1 {c["i2t_r1"]["mean"]:5.1f}/{c["t2i_r1"]["mean"]:5.1f} | '
                  f'Flickr {f["i2t_r1"]:5.1f}/{f["t2i_r1"]:5.1f}', flush=True)
            del m

    # ---- aggregate
    def agg(n, ds, k):
        v = np.array([r[ds][k] for r in res['runs'].values() if r['n_train'] == n])
        return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)) if len(v) else (np.nan, np.nan, 0)

    ks = ['i2t_r1', 'i2t_r5', 't2i_r1', 't2i_r5']
    L = ['# Data-scaling: MobileNetV3-S, cos+con+sim, 15 epochs (auto-generated by scripts/26_eval_scaling.py)\n',
         'Mean +- std over seeds. Fewer images also means fewer optimiser steps (585 / 1170 / 2340). '
         'Retention = student R@1 / CLIP R@1 on the same protocol.\n']
    for ds, title, ref in (('coco', 'COCO val2014 5K subset, 5-caption protocol', res['clip']['coco']),
                           ('flickr', 'Flickr30k test, 5-caption protocol', res['clip']['flickr'])):
        L.append(f'## {title}\n')
        L.append('| train images | seeds | ' + ' | '.join(k.replace('_', ' ').replace('r', 'R@') for k in ks) +
                 ' | i2t R@1 retained (%) | t2i R@1 retained (%) |')
        L.append('|---|---|' + '---|' * (len(ks) + 2))
        for n in SIZES:
            cells = []
            for k in ks:
                mu, sd, c = agg(n, ds, k)
                cells.append(f'{mu:.1f} +- {sd:.1f}')
            mi, mt = agg(n, ds, 'i2t_r1')[0], agg(n, ds, 't2i_r1')[0]
            L.append(f'| {n} | {agg(n, ds, "i2t_r1")[2]} | ' + ' | '.join(cells) +
                     f' | {100 * mi / ref["i2t_r1"]:.0f} | {100 * mt / ref["t2i_r1"]:.0f} |')
        L.append(f'| CLIP (teacher) | - | ' + ' | '.join(f'{ref[k]:.1f}' for k in ks) + ' | 100 | 100 |')
        L.append('')
    (DIST / 'SCALING_TABLE.md').write_text('\n'.join(L))
    json.dump(res, open(DIST / 'scaling_results.json', 'w'), indent=2)
    print('\n'.join(L))

    # ---- plot: retention vs training-set size
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for j, (k, title) in enumerate((('i2t_r1', 'image-to-text R@1'), ('t2i_r1', 'text-to-image R@1'))):
        for ds, label, color in (('coco', 'COCO (in-domain)', '#4C72B0'), ('flickr', 'Flickr30k (transfer)', '#DD8452')):
            ref = res['clip'][ds][k]
            mu = [100 * agg(n, ds, k)[0] / ref for n in SIZES]
            sd = [100 * agg(n, ds, k)[1] / ref for n in SIZES]
            axs[j].errorbar(SIZES, mu, yerr=sd, marker='o', capsize=4, label=label, color=color)
        axs[j].set_xscale('log')
        axs[j].set_xticks(SIZES)
        axs[j].set_xticklabels(['5K', '10K', '20K'])
        axs[j].xaxis.set_minor_formatter(plt.NullFormatter())
        axs[j].set_xlabel('training images (log)')
        axs[j].set_title(title)
        axs[j].grid(alpha=0.3)
    axs[0].set_ylabel('% of CLIP R@1 retained')
    axs[0].legend(fontsize=8)
    fig.suptitle('MobileNetV3-S data scaling (3 seeds; fixed 15 epochs, so fewer images = fewer steps)', fontsize=9)
    plt.tight_layout()
    plt.savefig(DIST / 'fig_scaling.png', dpi=160)
    print('saved', DIST / 'fig_scaling.png')


if __name__ == '__main__':
    main()
