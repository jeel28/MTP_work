#!/usr/bin/env python3
"""
Script 14: Extract frozen ImageNet-pretrained MobileNetV3-Small / EfficientNet-B0
features for the VG 5K eval images and measure backbone costs.

Uses exactly the same 5000 images as script 12/13 (results/features_vg_5k.pt), so
scripts 15 (efficiency study) and 16 (graphs on weak backbones) share splits.

Costs (params, FLOPs at 224x224 via torch FlopCounterMode, latency, peak memory)
are measured for CLIP ViT-B/32 image encoder as well, for a like-for-like table.

Outputs: results/features_backbones_5k.pt, results/backbone_costs.json
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode
from torchvision import models, transforms
from tqdm import tqdm
from transformers import CLIPModel

ROOT = Path(__file__).resolve().parent.parent
COCO = Path(str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco'))
VG_FEATURES = ROOT / 'results' / 'features_vg_5k.pt'
OUT_FEATS = ROOT / 'results' / 'features_backbones_5k.pt'
OUT_COSTS = ROOT / 'results' / 'backbone_costs.json'

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build(name):
    if name == 'mobilenet_v3_small':
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.classifier = nn.Identity()          # 576-d pooled features
        return m.eval()
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Identity()              # 1280-d pooled features
    return m.eval()


@torch.no_grad()
def measure(fn, params, device, x1, x32):
    with FlopCounterMode(display=False) as fc:
        fn(x1.cpu())
    flops = fc.get_total_flops()
    out = {'params': params, 'flops_per_image': flops}
    for tag, dev, x in (('cpu_bs1', torch.device('cpu'), x1), ('mps_bs32', device, x32)):
        if tag.startswith('mps') and dev.type != 'mps':
            continue
        xs = x.to(dev)
        for _ in range(3):
            fn(xs, dev)
        if dev.type == 'mps':
            torch.mps.synchronize()
        t0, n = time.time(), 10
        for _ in range(n):
            fn(xs, dev)
        if dev.type == 'mps':
            torch.mps.synchronize()
        out[f'latency_ms_per_image_{tag}'] = (time.time() - t0) / n / xs.size(0) * 1000
    return out


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    vg = torch.load(VG_FEATURES, weights_only=False)
    coco_ids = vg['coco_ids']
    ann = json.load(open(COCO / 'annotations' / 'captions_val2014.json'))
    fname = {im['id']: im['file_name'] for im in ann['images']}
    paths = [COCO / 'val2014' / fname[c] for c in coco_ids]

    x1, x32 = torch.randn(1, 3, 224, 224), torch.randn(32, 3, 224, 224)
    costs, feats = {}, {}

    for name in ('mobilenet_v3_small', 'efficientnet_b0'):
        model = build(name)
        params = sum(p.numel() for p in model.parameters())
        mods = {}

        def fn(x, dev=torch.device('cpu'), _n=name):
            if dev not in mods:
                mods[dev] = build(_n).to(dev)
            return mods[dev](x)
        costs[name] = measure(fn, params, device, x1, x32)

        model = model.to(device)
        out = []
        with torch.no_grad():
            for i in tqdm(range(0, len(paths), 64), desc=name):
                batch = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + 64]]).to(device)
                out.append(model(batch).float().cpu())
        feats[name] = torch.cat(out)
        costs[name]['feature_dim'] = feats[name].size(1)
        print(name, costs[name])

    clip = CLIPModel.from_pretrained(vg['model_name']).eval()
    vm = clip.vision_model
    cmods = {}

    def clip_fn(x, dev=torch.device('cpu')):
        if dev not in cmods:
            cmods[dev] = CLIPModel.from_pretrained(vg['model_name']).vision_model.eval().to(dev)
        return cmods[dev](pixel_values=x)
    costs['clip_vit_b32'] = measure(clip_fn, sum(p.numel() for p in vm.parameters()) + sum(p.numel() for p in clip.visual_projection.parameters()),
                                    device, x1, x32)
    costs['clip_vit_b32']['feature_dim'] = 512
    print('clip_vit_b32', costs['clip_vit_b32'])

    torch.save({'features': feats, 'coco_ids': coco_ids}, OUT_FEATS)
    json.dump(costs, open(OUT_COSTS, 'w'), indent=2)
    print(f"Saved {OUT_FEATS} and {OUT_COSTS}")


if __name__ == '__main__':
    main()
