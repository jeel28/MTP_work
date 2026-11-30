"""
23_eval_reference_model.py
--------------------------
Evaluates a published CLIP-style model (loaded with transformers.CLIPModel) with the
SAME protocol as the distilled students, so it can be used as a reference point:
  - same 5,000 COCO val2014 images (cached uint8 224x224, ~/mtp_cache/eval.pt)
  - same first caption per image (results/features_vg_5k.pt 'captions')
  - same 10 random 1000-image splits, 1000-way retrieval, R@1/5/10 both directions
The reference model uses ITS OWN text tower (students use frozen CLIP's text tower).

Sanity check: run with --model openai/clip-vit-base-patch32; it must reproduce the
CLIP teacher numbers (i2t R@1 51.95, t2i R@1 47.86) from the distillation results.

Also reports image-tower / text-tower parameters, GFLOPs and latency (PyTorch CPU and
MPS), measured the same way as scripts/20_benchmark_efficiency.py.

Usage:
  python3 23_eval_reference_model.py --model openai/clip-vit-base-patch32 --name clip_check --skip-latency
  python3 23_eval_reference_model.py --model wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M --name tinyclip_8m

Output: results/distill/reference_<name>.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / 'mtp_cache'
KEYS = ['i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10']


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


distill = load_module('distill', '19_distill_train.py')     # retrieval(), test_splits()
bench = load_module('bench', '20_benchmark_efficiency.py')  # latency_ms()


class ImageTower(torch.nn.Module):
    """uint8 224x224 -> L2-normalised embedding (vision tower + projection)."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.vision, self.proj = model.vision_model, model.visual_projection
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, u8):
        x = (u8.float() / 255.0 - self.mean) / self.std
        return F.normalize(self.proj(self.vision(pixel_values=x).pooler_output), dim=-1)


def n_params(mods):
    return sum(p.numel() for m in mods for p in m.parameters())


@torch.no_grad()
def embed_images(tower, u8, device, bs=128):
    tower = tower.to(device).eval()
    return torch.cat([tower(u8[i:i + bs].to(device)).float().cpu() for i in range(0, len(u8), bs)])


@torch.no_grad()
def embed_texts(model, tok, texts, device, bs=256):
    model = model.to(device).eval()
    out = []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors='pt').to(device)
        pooled = model.text_model(input_ids=t['input_ids'], attention_mask=t.get('attention_mask')).pooler_output
        out.append(F.normalize(model.text_projection(pooled), dim=-1).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--skip-latency', action='store_true')
    args = ap.parse_args()

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, '| model', args.model, flush=True)

    model = CLIPModel.from_pretrained(args.model).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    proc = AutoImageProcessor.from_pretrained(args.model)
    mean, std = list(proc.image_mean), list(proc.image_std)
    print('image size', getattr(proc, 'size', None), '| crop', getattr(proc, 'crop_size', None),
          '| mean', mean, '| std', std, flush=True)

    ev = torch.load(CACHE / 'eval.pt', weights_only=False)
    vg = torch.load(ROOT / 'results' / 'features_vg_5k.pt', weights_only=False)
    assert [int(i) for i in vg['coco_ids'][:len(ev['coco_ids'])]] == [int(i) for i in ev['coco_ids']], 'id mismatch'
    caps = list(vg['captions'][:len(ev['coco_ids'])])
    print('images', tuple(ev['images_u8'].shape), '| captions', len(caps), flush=True)

    tower = ImageTower(model, mean, std)
    zi = embed_images(tower, ev['images_u8'], device)
    zt = embed_texts(model, tok, caps, device)
    print('embeddings', tuple(zi.shape), tuple(zt.shape), flush=True)

    rows = [{'split_seed': s, **distill.retrieval(zi[idx], zt[idx])} for s, idx in distill.test_splits(len(zi))]
    summ = {k: {'mean': float(np.mean([r[k] for r in rows])), 'std': float(np.std([r[k] for r in rows]))} for k in KEYS}
    print('\nTEST (10 splits x 1000 images, first caption)')
    for k in KEYS:
        print(f'  {k}: {summ[k]["mean"]:.2f} +- {summ[k]["std"]:.2f}')

    tower_cpu = tower.cpu().eval()
    img_params = n_params([tower_cpu])
    txt_params = n_params([model.text_model, model.text_projection])
    x = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        tower_cpu(x)
    gflops = fc.get_total_flops() / 1e9
    print(f'\nimage tower: {img_params / 1e6:.2f}M params, {img_params * 4 / 1e6:.1f} MB fp32, {gflops:.2f} GFLOPs/img;'
          f' text tower: {txt_params / 1e6:.2f}M params', flush=True)

    lat = {}
    if not args.skip_latency:
        for dev in ['cpu', 'mps'] if torch.backends.mps.is_available() else ['cpu']:
            for bs in (1, 32):
                med, lo, hi = bench.latency_ms(tower_cpu, dev, bs, iters=30 if (dev == 'cpu' and bs == 32) else 50)
                lat[f'{dev}_bs{bs}'] = {'median': med, 'p05': lo, 'p95': hi, 'per_image_median': med / bs}
                print(f'  {dev:3s} bs={bs:2d}: median {med:8.2f} ms = {med / bs:7.2f} ms/img', flush=True)
                tower_cpu = tower_cpu.cpu()

    out = ROOT / 'results' / 'distill' / f'reference_{args.name}.json'
    json.dump({'model': args.model, 'protocol': 'first caption, 10 splits x 1000 images, COCO val2014 5K subset',
               'test': summ, 'per_split': rows, 'image_tower_params_M': img_params / 1e6,
               'image_tower_size_fp32_MB': img_params * 4 / 1e6, 'image_tower_GFLOPs': gflops,
               'text_tower_params_M': txt_params / 1e6, 'latency_ms': lat,
               'image_mean': mean, 'image_std': std}, open(out, 'w'), indent=2)
    print('\nsaved', out)


if __name__ == '__main__':
    main()
