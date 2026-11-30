"""
28_eval_variety.py
------------------
Variety experiment: does adding web-style data (Conceptual Captions) to the COCO training set improve transfer to
Flickr30k, beyond what extra COCO data gives?

Compared (MobileNetV3-Small, cos+con+sim, 15 epochs, 3 seeds each):
  COCO 10K            = mb_all_n10000_s{0,1,2}   (the 10K COCO images are the first 10K of the COCO 20K set)
  COCO 10K + CC3M 10K = mb_all_mixB_s{0,1,2}     (same COCO 10K + 10K CC3M images; 20K images, same steps as COCO 20K)
  COCO 20K            = mb_all_s{0,1,2}          (existing baseline)
  COCO 20K + CC3M 20K = mb_all_mixC_s{0,1,2}     (40K images, twice the optimiser steps; no COCO-only 40K control exists)
Evaluation (no training on either test set): COCO val2014 5K subset (5-caption protocol, 10 splits) and
Flickr30k test (5-caption protocol, one 1K gallery), exactly as scripts 24/25/26.

Usage:  HF_HUB_OFFLINE=1 python3 28_eval_variety.py
Output: results/distill/variety_results.json, VARIETY_TABLE.md, fig_variety.png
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
SEEDS = [0, 1, 2]
GROUPS = [('COCO 10K', lambda s: f'mb_all_n10000_s{s}'),
          ('COCO 10K + CC3M 10K', lambda s: f'mb_all_mixB_s{s}'),
          ('COCO 20K', lambda s: f'mb_all_s{s}'),
          ('COCO 20K + CC3M 20K', lambda s: f'mb_all_mixC_s{s}'),
          ('COCO 20K + CC3M 50K', lambda s: f'mb_all_mixD_s{s}')]   # 1 seed only (seed 0); other seeds are skipped


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


five = load_module('five', '24_eval_5caption.py')
tf = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                         transforms.CenterCrop(224), transforms.PILToTensor()])


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    clip = CLIPModel.from_pretrained(five.CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(five.CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(five.CLIP_ID)
    tower = five.ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))

    ev = torch.load(CACHE / 'eval.pt', weights_only=False)
    nC = len(ev['coco_ids'])
    ann = json.load(open(five.ANN))
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    zt_c = five.ref.embed_texts(clip, tok, [c for i in ev['coco_ids'] for c in caps[int(i)][:5]], device)
    coco_clip, _ = five.evaluate(five.ref.embed_images(tower, ev['images_u8'], device), zt_c, 5, nC)

    path = hf_hub_download('AnyModal/flickr30k', 'data/test-00000-of-00001.parquet', repo_type='dataset',
                           local_files_only=True)
    tbl = pq.read_table(path, columns=['image', 'original_alt_text']).to_pylist()
    u8_f = torch.stack([tf(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')) for r in tbl])
    zt_f = five.ref.embed_texts(clip, tok, [c.strip() for r in tbl for c in r['original_alt_text']], device)
    flk_clip = five.retrieval_multi(five.ref.embed_images(tower, u8_f, device), zt_f, 5)
    print(f'CLIP: COCO i2t/t2i R@1 {coco_clip["i2t_r1"]["mean"]:.1f}/{coco_clip["t2i_r1"]["mean"]:.1f} | '
          f'Flickr {flk_clip["i2t_r1"]:.1f}/{flk_clip["t2i_r1"]:.1f}', flush=True)

    res = {'clip': {'coco': {k: v['mean'] for k, v in coco_clip.items()}, 'flickr': flk_clip}, 'runs': {}}
    for gname, namefn in GROUPS:
        for s in SEEDS:
            name = namefn(s)
            ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
            if not ck.exists() or not js.exists():
                print(f'SKIP {name}: not finished', flush=True)
                continue
            cfg = json.load(open(js))['config']
            m = five.distill.Student(cfg['arch'], pretrained=False)
            m.load_state_dict(torch.load(ck, map_location='cpu'))
            m = m.to(device)
            c, _ = five.evaluate(five.distill.embed(m, ev['images_u8'], device), zt_c, 5, nC)
            f = five.retrieval_multi(five.distill.embed(m, u8_f, device), zt_f, 5)
            res['runs'][name] = {'group': gname, 'seed': s, 'coco': {k: v['mean'] for k, v in c.items()}, 'flickr': f}
            print(f'{name:20s} {gname:22s} COCO i2t/t2i R@1 {c["i2t_r1"]["mean"]:5.1f}/{c["t2i_r1"]["mean"]:5.1f} | '
                  f'Flickr {f["i2t_r1"]:5.1f}/{f["t2i_r1"]:5.1f}', flush=True)
            del m

    def agg(g, ds, k):
        v = np.array([r[ds][k] for r in res['runs'].values() if r['group'] == g])
        return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)) if len(v) else (np.nan, np.nan, 0)

    ks = ['i2t_r1', 'i2t_r5', 't2i_r1', 't2i_r5']
    L = ['# Variety experiment: MobileNetV3-S, cos+con+sim, 15 epochs (auto-generated by scripts/28_eval_variety.py)\n',
         'Mean +- std over seeds; 5-caption protocol; retention = student R@1 / CLIP R@1 on the same protocol. '
         'CC3M adds web-style image-caption pairs (1 noisy caption per image, repeated 5x in the cache). '
         'COCO 10K + CC3M 10K has the same number of images and optimiser steps as COCO 20K. COCO 20K + CC3M 20K has '
         'twice the images and twice the optimiser steps of COCO 20K (4680 vs 2340), so its comparison with COCO 20K mixes '
         '"more variety" with "more data and more training"; a COCO-only 40K control does not exist (only about 28K COCO '
         'train images are available locally).\n']
    for ds, title in (('flickr', 'Flickr30k test (transfer; never trained on)'), ('coco', 'COCO val2014 5K subset (in-domain)')):
        ref = res['clip'][ds]
        L.append(f'## {title}\n')
        L.append('| training data | seeds | i2t R@1 | i2t R@5 | t2i R@1 | t2i R@5 | i2t R@1 retained (%) | t2i R@1 retained (%) |')
        L.append('|---|---|---|---|---|---|---|---|')
        for g, _ in GROUPS:
            cells = [f'{agg(g, ds, k)[0]:.1f} +- {agg(g, ds, k)[1]:.1f}' for k in ks]
            L.append(f'| {g} | {agg(g, ds, "i2t_r1")[2]} | ' + ' | '.join(cells) +
                     f' | {100 * agg(g, ds, "i2t_r1")[0] / ref["i2t_r1"]:.0f} | {100 * agg(g, ds, "t2i_r1")[0] / ref["t2i_r1"]:.0f} |')
        L.append('| CLIP (teacher) | - | ' + ' | '.join(f'{ref[k]:.1f}' for k in ks) + ' | 100 | 100 |')
        L.append('')
    (DIST / 'VARIETY_TABLE.md').write_text('\n'.join(L))
    json.dump(res, open(DIST / 'variety_results.json', 'w'), indent=2)
    print('\n'.join(L))

    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    x = np.arange(len(GROUPS))
    w = 0.38
    for j, (k, title) in enumerate((('i2t_r1', 'image-to-text R@1'), ('t2i_r1', 'text-to-image R@1'))):
        for off, ds, label, color in ((-w / 2, 'coco', 'COCO (in-domain)', '#4C72B0'), (w / 2, 'flickr', 'Flickr30k (transfer)', '#DD8452')):
            ref = res['clip'][ds][k]
            mu = [100 * agg(g, ds, k)[0] / ref for g, _ in GROUPS]
            sd = [100 * agg(g, ds, k)[1] / ref for g, _ in GROUPS]
            axs[j].bar(x + off, mu, w, yerr=sd, capsize=4, label=label, color=color)
            for xi, v in zip(x + off, mu):
                axs[j].text(xi, v + 1, f'{v:.0f}', ha='center', fontsize=8)
        axs[j].set_xticks(x)
        axs[j].set_xticklabels([g.replace(' + ', '\n+ ') for g, _ in GROUPS], fontsize=8)
        axs[j].set_title(title)
        axs[j].grid(alpha=0.3, axis='y')
    axs[0].set_ylabel('% of CLIP R@1 retained')
    axs[0].legend(fontsize=8)
    fig.suptitle('Does web-style data improve transfer? (MobileNetV3-S, 3 seeds)', fontsize=9)
    plt.tight_layout()
    plt.savefig(DIST / 'fig_variety.png', dpi=160)
    print('saved', DIST / 'fig_variety.png')


if __name__ == '__main__':
    main()
