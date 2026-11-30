#!/usr/bin/env python3
"""
Script 10: Extract frozen pretrained CLIP features for the 5K graph test

Computes once (and caches) everything the graph experiment needs, so that
script 11 can train/compare variants in seconds:
  - image embeddings for the first 5000 COCO val2014 images
  - caption embeddings (first caption of each image) and caption text
  - node-phrase embeddings and padded node/adjacency tensors for the 5000
    knowledge-base graphs (data/knowledge_base.pkl, built from train2014,
    so there is no overlap with the val2014 evaluation images)

Output: results/features_5k.pt
"""

import json
import pickle
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent
COCO = Path(str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco'))
KB_PATH = ROOT.parent / 'data' / 'knowledge_base.pkl'
OUT = ROOT / 'results' / 'features_5k.pt'
NUM_IMAGES = 5000
MAX_NODES = 10
MODEL_NAME = 'openai/clip-vit-base-patch32'


def as_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output if getattr(out, 'pooler_output', None) is not None else out.last_hidden_state.mean(1)


@torch.no_grad()
def encode_texts(model, processor, texts, device, bs=128):
    feats = []
    for i in tqdm(range(0, len(texts), bs), desc='Text'):
        inp = processor(text=texts[i:i + bs], return_tensors='pt', padding=True, truncation=True, max_length=77).to(device)
        feats.append(F.normalize(as_tensor(model.get_text_features(**inp)), dim=-1).cpu())
    return torch.cat(feats)


@torch.no_grad()
def encode_images(model, processor, paths, device, bs=64):
    feats = []
    for i in tqdm(range(0, len(paths), bs), desc='Images'):
        imgs = [Image.open(p).convert('RGB') for p in paths[i:i + bs]]
        inp = processor(images=imgs, return_tensors='pt').to(device)
        feats.append(F.normalize(as_tensor(model.get_image_features(**inp)), dim=-1).cpu())
    return torch.cat(feats)


def main():
    t0 = time.time()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    # ---- COCO 5K (same selection rule as training scripts 2-7) ----
    ann = json.load(open(COCO / 'annotations' / 'captions_val2014.json'))
    images = ann['images'][:NUM_IMAGES]
    caps = {}
    for a in ann['annotations']:
        caps.setdefault(a['image_id'], []).append(a['caption'].strip())
    captions = [caps[im['id']][0] for im in images]
    paths = [COCO / 'val2014' / im['file_name'] for im in images]

    image_embeds = encode_images(model, processor, paths, device)
    caption_embeds = encode_texts(model, processor, captions, device)

    # ---- Knowledge-base graphs ----
    kb = pickle.load(open(KB_PATH, 'rb'))
    graphs = kb['graph_db']
    phrases = sorted({n for g in graphs for n in g['nodes']})
    phrase_idx = {p: i for i, p in enumerate(phrases)}
    phrase_embeds = encode_texts(model, processor, phrases, device)

    G = len(graphs)
    node_embeds = torch.zeros(G, MAX_NODES, 512)
    node_mask = torch.zeros(G, MAX_NODES, dtype=torch.bool)
    adjacency = torch.zeros(G, MAX_NODES, MAX_NODES)
    for gi, g in enumerate(graphs):
        nodes = g['nodes'][:MAX_NODES]
        local = {n: i for i, n in enumerate(nodes)}
        for i, n in enumerate(nodes):
            node_embeds[gi, i] = phrase_embeds[phrase_idx[n]]
            node_mask[gi, i] = True
        for e in g['edges']:
            s, d = e[0], e[1]
            if s in local and d in local:
                adjacency[gi, local[s], local[d]] = 1
                adjacency[gi, local[d], local[s]] = 1
    graph_embeds = F.normalize(torch.from_numpy(kb['embeddings']).float() if hasattr(kb['embeddings'], 'shape')
                               else torch.tensor(kb['embeddings']).float(), dim=-1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'image_embeds': image_embeds, 'caption_embeds': caption_embeds, 'captions': captions,
        'image_ids': [im['id'] for im in images],
        'graph_embeds': graph_embeds, 'node_embeds': node_embeds,
        'node_mask': node_mask, 'adjacency': adjacency,
        'model_name': MODEL_NAME, 'extract_seconds': time.time() - t0,
    }, OUT)
    print(f"Saved {OUT}  images={tuple(image_embeds.shape)} graphs={G} phrases={len(phrases)} "
          f"({time.time() - t0:.0f}s)")


if __name__ == '__main__':
    main()
