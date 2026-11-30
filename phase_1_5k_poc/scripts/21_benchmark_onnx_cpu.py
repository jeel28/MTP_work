"""
21_benchmark_onnx_cpu.py
------------------------
Fairer CPU latency comparison. The PyTorch CPU backend on this Mac runs depthwise
convolutions (MobileNet / EfficientNet) very slowly, so all three image towers are
exported to ONNX and timed with ONNX Runtime's CPU provider.

ONNX packages live in ~/mtp_cache/pylibs (appended to sys.path so torch keeps using
the system numpy). Exported .onnx files go to ~/mtp_cache/onnx.
Also checks that the ONNX output matches PyTorch (max abs diff).

Output: results/distill/efficiency_onnx_cpu.json
"""
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path.home() / 'mtp_cache' / 'pylibs'))   # append: do not shadow system numpy

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
bm = importlib.util.module_from_spec(s := importlib.util.spec_from_file_location('bench', ROOT / 'scripts' / '20_benchmark_efficiency.py'))
s.loader.exec_module(bm)
distill = bm.distill

ONNX_DIR = Path.home() / 'mtp_cache' / 'onnx'
ONNX_DIR.mkdir(parents=True, exist_ok=True)


def export(m, path):
    m = m.cpu().eval()
    x = torch.randint(0, 256, (1, 3, 224, 224), dtype=torch.uint8)
    torch.onnx.export(m, (x,), str(path), input_names=['u8'], output_names=['emb'],
                      dynamic_axes={'u8': {0: 'b'}, 'emb': {0: 'b'}}, opset_version=18, dynamo=False)


def ort_latency(sess, bs, warmup=10, iters=50):
    x = np.random.randint(0, 256, (bs, 3, 224, 224), dtype=np.uint8)
    for _ in range(warmup):
        sess.run(None, {'u8': x})
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {'u8': x})
        ts.append((time.perf_counter() - t0) * 1000)
    q = statistics.quantiles(ts, n=20)
    return statistics.median(ts), q[0], q[-1]


def main():
    torch.manual_seed(0)
    models = {
        'CLIP ViT-B/32 (teacher)': bm.ClipImage().eval(),
        'EfficientNet-B0 (student)': distill.Student('efficientnet_b0', pretrained=False).eval(),
        'MobileNetV3-Small (student)': distill.Student('mobilenet_v3_small', pretrained=False).eval(),
    }
    print('onnxruntime', ort.__version__, '| providers', ort.get_available_providers())
    out = {'onnxruntime': ort.__version__, 'models': {}}
    for name, m in models.items():
        path = ONNX_DIR / (name.split(' ')[0].replace('/', '_') + '.onnx')
        export(m, path)
        so = ort.SessionOptions()
        sess = ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])
        x = torch.randint(0, 256, (4, 3, 224, 224), dtype=torch.uint8)
        with torch.no_grad():
            ref = m(x).numpy()
        got = sess.run(None, {'u8': x.numpy()})[0]
        diff = float(np.abs(ref - got).max())
        row = {'onnx_max_abs_diff_vs_torch': diff, 'onnx_file_MB': path.stat().st_size / 1e6, 'latency_ms': {}}
        print(f'\n{name}: ONNX file {row["onnx_file_MB"]:.1f} MB, max|torch-onnx| = {diff:.2e}')
        for bs in (1, 32):
            med, lo, hi = ort_latency(sess, bs, iters=30 if bs == 32 else 50)
            row['latency_ms'][f'cpu_ort_bs{bs}'] = {'median': med, 'p05': lo, 'p95': hi,
                                                    'per_image_median': med / bs, 'img_per_s': 1000 * bs / med}
            print(f'  cpu(ORT) bs={bs:2d}: median {med:8.2f} ms (p05 {lo:.2f}, p95 {hi:.2f}) = {med / bs:7.2f} ms/img, {1000 * bs / med:7.1f} img/s')
        out['models'][name] = row
    base = out['models']['CLIP ViT-B/32 (teacher)']['latency_ms']
    for r in out['models'].values():
        r['speedup_vs_clip_x'] = {k: base[k]['median'] / v['median'] for k, v in r['latency_ms'].items()}
    dst = ROOT / 'results' / 'distill' / 'efficiency_onnx_cpu.json'
    dst.write_text(json.dumps(out, indent=2))
    print('\nsaved', dst)


if __name__ == '__main__':
    main()
