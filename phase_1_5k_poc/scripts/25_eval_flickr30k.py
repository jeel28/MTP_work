"""
25_eval_flickr30k.py
--------------------
Transfer test on Flickr30k (Karpathy test split: 1,000 images x 5 captions).

The distilled students were trained on COCO only, so this is zero-shot transfer for them.
TinyCLIP (trained on YFCC-15M) and CLIP are also zero-shot here. Evaluation only; no retraining.

Protocol (standard Flickr30k 1K test): one gallery of 1000 images / 5000 captions.
  i2t: hit if ANY of the image's 5 captions is in the top-K of 5000
  t2i: each of the 5000 captions is a query over 1000 images
Also reports the 1-caption variant (first caption only) for comparison with the COCO tables.

Data: AnyModal/flickr30k test parquet (already in the Hugging Face cache, read with
local files only). Images are decoded in memory with the same preprocessing as the COCO cache
(bicubic resize to 224, center-crop 224). Nothing is written outside the project folder.

Usage:  HF_HUB_OFFLINE=1 python3 25_eval_flickr30k.py
Output: results/distill/flickr30k_results.json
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
KEYS = ['i2t_r1', 'i2t_r5', 'i2t_r10', 't2i_r1', 't2i_r5', 't2i_r10']


def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


five = load_module('five', '24_eval_5caption.py')   # retrieval_multi, STUDENTS, ids, ref, distill

tf = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),
])


def show(tag, r):
    print(f'{tag:34s} ' + '  '.join(f'{k} {r[k]:5.2f}' for k in KEYS), flush=True)


def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device, flush=True)

    path = hf_hub_download('AnyModal/flickr30k', 'data/test-00000-of-00001.parquet',
                           repo_type='dataset', local_files_only=True)
    tbl = pq.read_table(path, columns=['image', 'original_alt_text', 'split', 'filename']).to_pylist()
    assert all(r['split'] == 'test' for r in tbl) and len(tbl) == 1000, 'unexpected split'
    caps = [[c.strip() for c in r['original_alt_text']] for r in tbl]
    assert all(len(c) == 5 for c in caps), 'an image does not have exactly 5 captions'
    u8 = torch.stack([tf(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')) for r in tbl])
    n = len(u8)
    flat = [c for cs in caps for c in cs]
    print(f'images {tuple(u8.shape)} {u8.dtype} | captions {len(flat)} | e.g. "{caps[0][0]}"', flush=True)

    out = {'protocol': 'Flickr30k Karpathy test, 1000 images x 5 captions, single 1K gallery (no splits)',
           'n_images': n, 'models': {}}

    # ---------------- CLIP (own text tower); its text embeddings are also used by the students ----------------
    clip = CLIPModel.from_pretrained(five.CLIP_ID).eval()
    tok = AutoTokenizer.from_pretrained(five.CLIP_ID)
    proc = AutoImageProcessor.from_pretrained(five.CLIP_ID)
    tower = five.ref.ImageTower(clip, list(proc.image_mean), list(proc.image_std))
    zi_clip = five.ref.embed_images(tower, u8, device)
    zt_clip = five.ref.embed_texts(clip, tok, flat, device)
    first = zt_clip.view(n, 5, -1)[:, 0]

    one, five_c = five.retrieval_multi(zi_clip, first, 1), five.retrieval_multi(zi_clip, zt_clip, 5)
    print('\n--- Flickr30k 1K test ---')
    show('CLIP ViT-B/32 (teacher) 5-cap', five_c)
    show('CLIP ViT-B/32 (teacher) 1-cap', one)
    plausible = 70 <= five_c['i2t_r1'] <= 90 and 50 <= five_c['t2i_r1'] <= 70
    print('PLAUSIBILITY (CLIP i2t R@1 in 70-90, t2i R@1 in 50-70):', 'OK' if plausible else 'OUT OF RANGE - check data/preprocessing',
          flush=True)
    out['models']['clip'] = {'one_caption': one, 'five_caption': five_c}
    out['clip_plausible'] = bool(plausible)

    # ---------------- students (frozen CLIP text tower, trained on COCO only) ----------------
    for name in five.STUDENTS:
        ck, js = DIST / 'ckpt' / f'{name}.pt', DIST / f'{name}.json'
        if not ck.exists() or not js.exists():
            print(f'SKIP {name}: checkpoint or result json missing', flush=True)
            continue
        cfg = json.load(open(js))['config']
        m = five.distill.Student(cfg['arch'], pretrained=False)
        m.load_state_dict(torch.load(ck, map_location='cpu'))
        zi = five.distill.embed(m.to(device), u8, device)
        r1, r5 = five.retrieval_multi(zi, first, 1), five.retrieval_multi(zi, zt_clip, 5)
        show(name + ' 5-cap', r5)
        out['models'][name] = {'arch': cfg['arch'], 'losses': cfg['losses'], 'seed': cfg['seed'],
                               'one_caption': r1, 'five_caption': r5,
                               'cos_to_clip_img': float((zi * zi_clip).sum(-1).mean())}
        del m

    # ---------------- TinyCLIP reference ----------------
    tm = CLIPModel.from_pretrained(five.TINY_ID).eval()
    ttok = AutoTokenizer.from_pretrained(five.TINY_ID)
    tproc = AutoImageProcessor.from_pretrained(five.TINY_ID)
    ttower = five.ref.ImageTower(tm, list(tproc.image_mean), list(tproc.image_std))
    zi_t = five.ref.embed_images(ttower, u8, device)
    zt_t = five.ref.embed_texts(tm, ttok, flat, device)
    r1, r5 = five.retrieval_multi(zi_t, zt_t.view(n, 5, -1)[:, 0], 1), five.retrieval_multi(zi_t, zt_t, 5)
    show('TinyCLIP ViT-8M/16 5-cap', r5)
    out['models']['tinyclip_8m'] = {'one_caption': r1, 'five_caption': r5}

    path_out = DIST / 'flickr30k_results.json'
    json.dump(out, open(path_out, 'w'), indent=2)
    print('\nsaved', path_out)


if __name__ == '__main__':
    main()
