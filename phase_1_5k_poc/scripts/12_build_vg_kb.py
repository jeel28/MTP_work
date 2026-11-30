#!/usr/bin/env python3
"""
Script 12: Build the rich-graph (Visual Genome) knowledge base + 5K features

Richer graphs: Visual Genome scene graphs (objects + labelled relations such as
"man -riding- horse") instead of noun-phrase lists from captions.

Protocol (no leakage):
  * Eval set  : first 5000 COCO val2014 images that also have a VG scene graph.
  * KB (RAG)  : scene graphs of every OTHER COCO-linked VG image (train2014 + remaining val2014).
  * Oracle    : each eval image's OWN graph (privileged; upper bound only, never used as retrieval).

Everything is encoded once with frozen CLIP ViT-B/32 and cached.

Output: results/features_vg_5k.pt
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent
VG = ROOT.parent / 'data' / 'visual_genome'
COCO = Path(str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco'))
OUT = ROOT / 'results' / 'features_vg_5k.pt'
NUM_EVAL = 5000
MAX_NODES = 20
MAX_EDGES = 20
MIN_TRIPLES = 3
MODEL_NAME = 'openai/clip-vit-base-patch32'


def as_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output if getattr(out, 'pooler_output', None) is not None else out.last_hidden_state.mean(1)


@torch.no_grad()
def encode_texts(model, processor, texts, device, bs=256, desc='Text'):
    feats = []
    for i in tqdm(range(0, len(texts), bs), desc=desc):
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


def clean(s):
    return ' '.join(str(s).lower().strip().split())


def obj_name(o):
    return clean(o['name'] if 'name' in o else o['names'][0])


def triples_of(rels):
    seen, out = set(), []
    for r in rels:
        t = (obj_name(r['subject']), clean(r['predicate']), obj_name(r['object']))
        if t[1] and t not in seen:
            seen.add(t)
            out.append(t)
        if len(out) >= MAX_EDGES:
            break
    return out


def main():
    t0 = time.time()
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

    # ---- COCO captions / file names ----
    coco = {}
    for split in ('val2014', 'train2014'):
        ann = json.load(open(COCO / 'annotations' / f'captions_{split}.json'))
        caps = {}
        for a in ann['annotations']:
            caps.setdefault(a['image_id'], []).append(a['caption'].strip())
        for im in ann['images']:
            coco[im['id']] = {'path': COCO / split / im['file_name'], 'caption': caps[im['id']][0], 'split': split}

    # ---- VG graphs for COCO-linked images ----
    meta = {m['image_id']: m['coco_id'] for m in json.load(open(VG / 'image_data.json')) if m['coco_id'] in coco}
    rels = json.load(open(VG / 'relationships.json'))
    graphs = {}
    for r in rels:
        cid = meta.get(r['image_id'])
        if cid is None:
            continue
        tr = triples_of(r['relationships'])
        if len(tr) >= MIN_TRIPLES:
            graphs[cid] = tr
    del rels

    eval_ids = [c for c in sorted(graphs) if coco[c]['split'] == 'val2014'][:NUM_EVAL]
    eval_set = set(eval_ids)
    kb_ids = [c for c in sorted(graphs) if c not in eval_set]
    all_ids = kb_ids + eval_ids                                  # KB rows first, eval (oracle) rows after
    print(f"eval images {len(eval_ids)}  KB graphs {len(kb_ids)}  avg triples {sum(len(graphs[c]) for c in all_ids) / len(all_ids):.1f}")

    # ---- phrase table (object names + predicates) ----
    phrases = sorted({p for c in all_ids for t in graphs[c] for p in t})
    pidx = {p: i for i, p in enumerate(phrases)}
    print(f"unique phrases {len(phrases)}")

    G = len(all_ids)
    node_ids = torch.full((G, MAX_NODES), -1, dtype=torch.long)
    edge_src = torch.zeros(G, MAX_EDGES, dtype=torch.long)
    edge_dst = torch.zeros(G, MAX_EDGES, dtype=torch.long)
    edge_pred = torch.full((G, MAX_EDGES), -1, dtype=torch.long)
    for gi, c in enumerate(all_ids):
        local = {}
        for ei, (s, p, o) in enumerate(graphs[c]):
            for n in (s, o):
                if n not in local and len(local) < MAX_NODES:
                    local[n] = len(local)
                    node_ids[gi, local[n]] = pidx[n]
            if s in local and o in local:
                edge_src[gi, ei], edge_dst[gi, ei], edge_pred[gi, ei] = local[s], local[o], pidx[p]

    graph_text = [' . '.join(f'{s} {p} {o}' for s, p, o in graphs[c][:12]) for c in all_ids]

    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    phrase_embeds = encode_texts(model, processor, phrases, device, desc='Phrases')
    graph_embeds = encode_texts(model, processor, graph_text, device, desc='Graph text')
    caption_embeds = encode_texts(model, processor, [coco[c]['caption'] for c in eval_ids], device, desc='Captions')
    image_embeds = encode_images(model, processor, [coco[c]['path'] for c in eval_ids], device)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'image_embeds': image_embeds, 'caption_embeds': caption_embeds,
        'captions': [coco[c]['caption'] for c in eval_ids], 'coco_ids': eval_ids,
        'num_kb': len(kb_ids), 'graph_embeds': graph_embeds,           # rows [0,num_kb) = KB, [num_kb,G) = oracle
        'phrase_embeds': phrase_embeds, 'node_ids': node_ids,
        'edge_src': edge_src, 'edge_dst': edge_dst, 'edge_pred': edge_pred,
        'sample_graph_text': graph_text[:5], 'model_name': MODEL_NAME,
    }, OUT)
    print(f"Saved {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == '__main__':
    main()
