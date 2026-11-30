"""
20_benchmark_efficiency.py
--------------------------
Parameters, FLOPs, fp32 size and latency of the CLIP ViT-B/32 image tower versus
the distilled students (MobileNetV3-Small, EfficientNet-B0).

Only the IMAGE tower is compared: the text tower stays frozen CLIP in every
configuration, and caption embeddings are cached, so only the image encoder
changes at query time.

Weights do not affect timing, so students are built with pretrained=False
(no downloads). CLIP is loaded from the local HuggingFace cache.

Output: results/distill/efficiency.json
"""
import importlib.util
import json
import statistics
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import CLIPModel

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('distill', ROOT / 'scripts' / '19_distill_train.py')
distill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(distill)


class ClipImage(torch.nn.Module):
    """CLIP ViT-B/32 image tower incl. projection, taking uint8 224x224 like the students."""

    def __init__(self):
        super().__init__()
        m = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
        self.vision = m.vision_model
        self.proj = m.visual_projection
        self.register_buffer('mean', torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

    def forward(self, u8):
        x = (u8.float() / 255.0 - self.mean) / self.std
        z = self.proj(self.vision(pixel_values=x).pooler_output)
        return torch.nn.functional.normalize(z, dim=-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def gflops(m, device='cpu'):
    x = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops() / 1e9  # counts a multiply-add as 2 FLOPs


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


@torch.no_grad()
def latency_ms(m, device, bs, warmup=10, iters=50):
    m = m.to(device).eval()
    x = torch.randint(0, 256, (bs, 3, 224, 224), dtype=torch.uint8, device=device)
    for _ in range(warmup):
        m(x)
    sync(device)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        m(x)
        sync(device)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), statistics.quantiles(ts, n=20)[0], statistics.quantiles(ts, n=20)[-1]


def main():
    torch.manual_seed(0)
    models = {
        'CLIP ViT-B/32 (teacher)': ClipImage().eval(),
        'EfficientNet-B0 (student)': distill.Student('efficientnet_b0', pretrained=False).eval(),
        'MobileNetV3-Small (student)': distill.Student('mobilenet_v3_small', pretrained=False).eval(),
    }
    devices = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else [])
    print('torch', torch.__version__, '| cpu threads', torch.get_num_threads(), '| devices', devices)

    out = {'torch': torch.__version__, 'cpu_threads': torch.get_num_threads(), 'models': {}}
    for name, m in models.items():
        m = m.cpu()
        p = n_params(m)
        fl = gflops(m)
        row = {'params_M': p / 1e6, 'size_fp32_MB': p * 4 / 1e6, 'GFLOPs_per_image': fl, 'latency_ms': {}}
        print(f'\n{name}: {p / 1e6:.2f}M params, {p * 4 / 1e6:.1f} MB fp32, {fl:.2f} GFLOPs/img')
        for dev in devices:
            for bs in (1, 32):
                med, lo, hi = latency_ms(m, dev, bs, iters=30 if (dev == 'cpu' and bs == 32) else 50)
                row['latency_ms'][f'{dev}_bs{bs}'] = {
                    'median': med, 'p05': lo, 'p95': hi, 'per_image_median': med / bs, 'img_per_s': 1000 * bs / med}
                print(f'  {dev:3s} bs={bs:2d}: median {med:8.2f} ms  (p05 {lo:.2f}, p95 {hi:.2f})  '
                      f'= {med / bs:7.2f} ms/img, {1000 * bs / med:7.1f} img/s')
            m = m.cpu()
        out['models'][name] = row

    # speed-up / reduction relative to CLIP
    base = out['models']['CLIP ViT-B/32 (teacher)']
    for name, r in out['models'].items():
        r['vs_clip'] = {
            'param_reduction_x': base['params_M'] / r['params_M'],
            'flops_reduction_x': base['GFLOPs_per_image'] / r['GFLOPs_per_image'],
            'speedup_x': {k: base['latency_ms'][k]['median'] / v['median'] for k, v in r['latency_ms'].items()},
        }
    dst = ROOT / 'results' / 'distill' / 'efficiency.json'
    dst.write_text(json.dumps(out, indent=2))
    print('\nsaved', dst)


if __name__ == '__main__':
    main()
