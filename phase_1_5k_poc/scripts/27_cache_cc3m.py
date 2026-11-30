"""
27_cache_cc3m.py
----------------
Builds a teacher cache from Conceptual Captions (CC3M) so the students can be distilled on more varied,
web-style image-caption data than COCO alone (variety experiment for the weak Flickr30k transfer).

Reads the already downloaded webdataset shards (Hugging Face cache, local files only) of pixparse/cc3m-wds,
takes the first N decodable images in shard order, and produces the SAME format as the COCO train cache:
  images_u8    [N, 3, 224, 224] uint8  (bicubic resize to 224, center-crop 224; same as scripts 18/25)
  teacher_img  [N, 512]       frozen CLIP ViT-B/32 image embedding (L2-normalised)
  teacher_txt  [N, 5, 512]    frozen CLIP caption embedding. CC3M has ONE caption per image, so it is repeated 5x
                              (the training loop samples one of 5 captions per step; here all 5 are identical).
CLIP is only used to build the cache; the student training never runs CLIP.

Usage:  HF_HUB_OFFLINE=1 python3 27_cache_cc3m.py --n 10000 --shards 0,1
Output: ~/mtp_cache/cc3m_<n>.pt  (outside the OneDrive project folder, like the other caches)
"""
import argparse
import importlib.util
import io
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / 'mtp_cache'


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


c18 = load_module('c18', '18_cache_teacher.py')   # tf (preprocessing), encode_images, encode_texts, MODEL


def read_shard(path):
    """Yield (key, jpg_bytes, caption) in file order."""
    pending = {}
    with tarfile.open(path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.rsplit('.', 1)
            if ext not in ('jpg', 'txt'):
                continue
            pending.setdefault(key, {})[ext] = tf.extractfile(m).read()
            if 'jpg' in pending[key] and 'txt' in pending[key]:
                d = pending.pop(key)
                yield key, d['jpg'], d['txt'].decode('utf-8').strip()


def decode(item):
    key, jpg, cap = item
    try:
        if not cap:
            return None
        return key, c18.tf(Image.open(io.BytesIO(jpg)).convert('RGB')), cap
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--shards', default='0,1')
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)
    t0 = time.time()
    keys, caps, skipped = [], [], 0
    u8 = torch.empty((args.n, 3, 224, 224), dtype=torch.uint8)     # preallocated: avoids a 2x memory peak
    k = 0
    for sh in [int(s) for s in args.shards.split(',')]:
        path = hf_hub_download('pixparse/cc3m-wds', f'cc3m-train-{sh:04d}.tar', repo_type='dataset',
                               local_files_only=True)
        items = list(read_shard(path))
        with ThreadPoolExecutor(args.threads) as ex:
            out = list(ex.map(decode, items))
        for key, r in zip([i[0] for i in items], out):
            if r is None:
                skipped += 1
                continue
            if k < args.n:
                u8[k] = r[1]
                keys.append(f'{sh:04d}/{r[0]}')
                caps.append(r[2])
                k += 1
        del items, out
        print(f'shard {sh}: kept so far {k}, skipped {skipped}, {time.time() - t0:.0f}s', flush=True)
        if k >= args.n:
            break
    assert k >= args.n, f'only {k} images decoded, need {args.n}; add more shards'
    print(f'images {tuple(u8.shape)} {u8.dtype}; example caption: "{caps[0]}"', flush=True)

    model = CLIPModel.from_pretrained(c18.MODEL).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(c18.MODEL)
    t1 = time.time()
    img_emb = c18.encode_images(model, u8, device)
    txt_emb = c18.encode_texts(model, tok, caps, device, desc='cc3m captions')          # [N, 512]
    print(f'CLIP teacher embeddings done in {time.time() - t1:.0f}s', flush=True)
    txt5 = txt_emb.unsqueeze(1).repeat(1, 5, 1).contiguous()                          # [N, 5, 512] (identical caption)

    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f'cc3m_{args.n}.pt'
    torch.save({'images_u8': u8, 'teacher_img': img_emb, 'teacher_txt': txt5, 'ids': keys, 'captions': caps}, out)
    cos = (img_emb * txt_emb).sum(-1)
    print(f'saved {out} ({out.stat().st_size / 1e9:.2f} GB) | CLIP image-caption cosine mean {cos.mean():.3f} '
          f'(COCO is about 0.30) | total {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
