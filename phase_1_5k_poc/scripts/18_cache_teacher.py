#!/usr/bin/env python3
"""
Script 18: Cache CLIP teacher outputs for distillation (run ONCE).

Fixes the main flaw of script 17, which called CLIP on every training batch.
Here the frozen CLIP ViT-B/32 teacher is run one time and everything the student
needs is stored on disk:

  train split  : N_TRAIN random COCO train2014 images
                 - uint8 224x224 image tensors (CLIP resize-224 + center-crop)
                 - teacher image embeddings            [N, 512]  (L2-normalised)
                 - teacher text embeddings of 5 captions [N, 5, 512] (L2-normalised)
  val split    : N_VAL further train2014 images (model selection, never test data)
  eval split   : the same 5000 val2014 images used by scripts 11-16
                 (features_vg_5k.pt coco_ids), so numbers are comparable
                 - uint8 tensors, teacher image embeds, caption embeds (1st caption)

No val2014 image is ever used for training.

The cache is written OUTSIDE the OneDrive folder (default ~/mtp_cache) to avoid
syncing several GB.

Usage:
  python 18_cache_teacher.py --limit 200          # timing / sanity check
  python 18_cache_teacher.py                      # full run (20K train + 1K val + 5K eval)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parent.parent
COCO = Path(str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco'))
MODEL = 'openai/clip-vit-base-patch32'
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

tf = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),                      # uint8 [3,224,224]
])


def is_local(p):
    s = p.stat()
    return s.st_blocks > 0 or s.st_size == 0


class Imgs(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return tf(Image.open(self.paths[i]).convert('RGB'))


@torch.no_grad()
def encode_images(model, u8, device, bs=128):
    out = []
    for i in range(0, len(u8), bs):
        x = u8[i:i + bs].to(device).float() / 255.0
        x = (x - CLIP_MEAN.to(device)) / CLIP_STD.to(device)
        e = model.visual_projection(model.vision_model(pixel_values=x).pooler_output)
        out.append(F.normalize(e, dim=-1).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def encode_texts(model, tok, texts, device, bs=512, desc='text'):
    out = []
    for i in tqdm(range(0, len(texts), bs), desc=desc):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=77, return_tensors='pt').to(device)
        e = model.text_projection(model.text_model(input_ids=t['input_ids'], attention_mask=t['attention_mask']).pooler_output)
        out.append(F.normalize(e, dim=-1).float().cpu())
    return torch.cat(out)


class ZipImgs(Dataset):
    """Read images straight from a zip (read-only), e.g. ~/Downloads/val2014.zip."""

    def __init__(self, zip_path, members):
        self.zip_path, self.members, self.zf = zip_path, members, None

    def __len__(self):
        return len(self.members)

    def __getitem__(self, i):
        import io
        import zipfile
        if self.zf is None:                       # one handle per worker process
            self.zf = zipfile.ZipFile(self.zip_path)
        return tf(Image.open(io.BytesIO(self.zf.read(self.members[i]))).convert('RGB'))


def load_images(paths, workers, desc):
    loader = DataLoader(Imgs(paths), batch_size=64, shuffle=False, num_workers=workers)
    return torch.cat([b for b in tqdm(loader, desc=desc)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-train', type=int, default=20000)
    ap.add_argument('--n-val', type=int, default=1000)
    ap.add_argument('--limit', type=int, default=0, help='if >0 use this many images per split (sanity run)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--splits', default='train,val,eval', help='comma list of: train,val,eval')
    ap.add_argument('--out-dir', default=str(Path.home() / 'mtp_cache'))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device', device)

    model = CLIPModel.from_pretrained(MODEL).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(MODEL)
    t_all = time.time()

    # ---------------- train / val from train2014 ----------------
    ann = json.load(open(COCO / 'annotations' / 'captions_train2014.json'))
    fname = {im['id']: im['file_name'] for im in ann['images']}
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    # The COCO folder lives in OneDrive with "files on demand": reading a cloud-only
    # file triggers a download that can stall indefinitely. Only use images that are
    # physically on disk (st_blocks > 0); stat() does not trigger a download.
    ids = sorted(i for i in fname if len(caps.get(i, [])) >= 5 and is_local(COCO / 'train2014' / fname[i]))
    print(f'train2014 images available locally with >=5 captions: {len(ids)}', flush=True)
    assert len(ids) >= (args.limit or args.n_train + args.n_val), 'not enough local images'
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ids))
    n_tr = args.limit or args.n_train
    n_va = args.limit or args.n_val
    tr_ids = [ids[i] for i in perm[:n_tr]]
    va_ids = [ids[i] for i in perm[n_tr:n_tr + n_va]]

    splits = args.splits.split(',')
    for name, sel in (('val', va_ids), ('train', tr_ids)):
        if name not in splits:
            continue
        t0 = time.time()
        paths = [COCO / 'train2014' / fname[i] for i in sel]
        u8 = load_images(paths, args.workers, f'{name} images')
        t1 = time.time()
        img_emb = encode_images(model, u8, device)
        t2 = time.time()
        flat = [c for i in sel for c in caps[i][:5]]
        txt_emb = encode_texts(model, tok, flat, device, desc=f'{name} captions').view(len(sel), 5, 512)
        t3 = time.time()
        torch.save({'images_u8': u8, 'teacher_img': img_emb, 'teacher_txt': txt_emb, 'coco_ids': sel},
                   out / f'{name}{"_limit" if args.limit else ""}.pt')
        print(f'[{name}] n={len(sel)} decode {t1 - t0:.0f}s  clip-img {t2 - t1:.0f}s  clip-txt {t3 - t2:.0f}s')

    # ---------------- eval: the 5K val2014 images from earlier experiments ----------------
    if 'eval' not in splits:
        print(f'TOTAL {time.time() - t_all:.0f}s   cache dir: {out}')
        return
    vg = torch.load(ROOT / 'results' / 'features_vg_5k.pt', weights_only=False)
    ev_ids = vg['coco_ids'][:args.limit] if args.limit else vg['coco_ids']
    vann = json.load(open(COCO / 'annotations' / 'captions_val2014.json'))
    vname = {im['id']: im['file_name'] for im in vann['images']}
    # Evaluation images are read from the downloaded zip (read-only); the OneDrive copy
    # is mostly cloud-only and downloads stall.
    zip_path = Path.home() / 'Downloads' / 'val2014.zip'
    members = [f'val2014/{vname[i]}' for i in ev_ids]
    t0 = time.time()
    loader = DataLoader(ZipImgs(zip_path, members), batch_size=64, shuffle=False, num_workers=args.workers)
    u8 = torch.cat([b for b in tqdm(loader, desc='eval images (from zip)')])
    img_emb = encode_images(model, u8, device)
    cap_emb = vg['caption_embeds'][:len(ev_ids)]
    cap_emb = F.normalize(cap_emb.float(), dim=-1)
    # consistency check against the embeddings used in earlier experiments
    old = F.normalize(vg['image_embeds'][:len(ev_ids)].float(), dim=-1)
    cos = (img_emb * old).sum(-1)
    print(f'[eval] n={len(ev_ids)} {time.time() - t0:.0f}s  cos(new teacher, old teacher): mean {cos.mean():.4f} min {cos.min():.4f}')
    torch.save({'images_u8': u8, 'teacher_img': img_emb, 'caption_emb': cap_emb, 'coco_ids': ev_ids},
               out / f'eval{"_limit" if args.limit else ""}.pt')
    print(f'TOTAL {time.time() - t_all:.0f}s   cache dir: {out}')


if __name__ == '__main__':
    main()
