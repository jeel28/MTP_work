#!/usr/bin/env python3
"""Pre-download the cloud-only OneDrive val2014 eval images (reads trigger download)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
COCO = Path(str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco'))
vg = torch.load(ROOT / 'results' / 'features_vg_5k.pt', weights_only=False)
fn = {i['id']: i['file_name'] for i in json.load(open(COCO / 'annotations' / 'captions_val2014.json'))['images']}
paths = [COCO / 'val2014' / fn[i] for i in vg['coco_ids']]
todo = [p for p in paths if os.stat(p).st_blocks == 0]
print(f'{len(todo)} cloud-only eval images to fetch', flush=True)
t0, done = time.time(), 0
def get(p):
    return len(open(p, 'rb').read())
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
    for _ in ex.map(get, todo):
        done += 1
        if done % 20 == 0:
            r = done / (time.time() - t0)
            print(f'{done}/{len(todo)}  {r:.2f} files/s  eta {(len(todo) - done) / r / 60:.0f} min', flush=True)
print('DONE', time.time() - t0, flush=True)
