#!/usr/bin/env python3
"""
Build caption-based knowledge base from COCO captions
Instead of extracting graphs, use original captions as retrieval database
"""

import json
import os
import pickle
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from models.clip_baseline import CLIPBaseline
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    config_path = str(Path(__file__).resolve().parents[0] / 'configs/default.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_caption_knowledge_base():
    """Build knowledge base from COCO captions (not graphs)"""
    
    print("\n" + "="*80)
    print("BUILDING CAPTION-BASED KNOWLEDGE BASE FROM COCO")
    print("="*80)
    
    # Load config
    config = load_config()
    
    # Load COCO annotations
    annotations_path = os.path.join(
        config['DATASET']['annotations_dir'],
        'captions_train2014.json'
    )
    
    print(f"\n📂 Loading COCO annotations from: {annotations_path}")
    with open(annotations_path, 'r') as f:
        coco_data = json.load(f)
    
    print(f"✓ Loaded {len(coco_data['images'])} images with {len(coco_data['annotations'])} captions")
    
    # Initialize CLIP encoder
    print("\n🔧 Initializing CLIP encoder...")
    clip_baseline = CLIPBaseline(config['MODEL']['clip_model'], freeze_encoders=True, device='mps')
    
    # Extract unique captions (limit to 5000 for speed)
    print("\n📊 Extracting unique captions...")
    unique_captions = {}
    for ann in coco_data['annotations']:
        caption = ann['caption'].strip()
        if caption not in unique_captions:
            unique_captions[caption] = True
    
    captions_list = list(unique_captions.keys())[:5000]
    print(f"📍 Using {len(captions_list)} unique captions")
    
    # Encode captions to embeddings
    print("\n🔍 Encoding captions with CLIP text encoder...")
    embeddings = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(captions_list), 32), desc="Encoding"):
            batch_captions = captions_list[i:i+32]
            batch_embeddings = clip_baseline.encode_text(batch_captions)  # [B, 512]
            embeddings.append(batch_embeddings.cpu().numpy())
    
    embeddings_array = np.vstack(embeddings)  # [5000, 512]
    print(f"✓ Encoded {len(captions_list)} captions to embeddings [5000, 512]")
    
    # Save knowledge base
    kb_path = str(Path(__file__).resolve().parents[0] / 'data/caption_kb.pkl')
    os.makedirs(os.path.dirname(kb_path), exist_ok=True)
    
    print(f"\n💾 Saving caption knowledge base to {kb_path}...")
    with open(kb_path, 'wb') as f:
        pickle.dump({
            'captions': captions_list,
            'embeddings': embeddings_array,
            'num_captions': len(captions_list),
            'embedding_type': 'CLIP-text-encoder',
            'embedding_dim': 512
        }, f)
    
    print(f"✓ Caption KB saved: {len(captions_list)} captions with CLIP embeddings")
    
    # Print statistics
    print("\n" + "="*80)
    print("CAPTION KNOWLEDGE BASE STATISTICS")
    print("="*80)
    print(f"Total captions: {len(captions_list)}")
    print(f"Embeddings type: CLIP text encoder (semantic)")
    print(f"Embeddings dimension: 512")
    print(f"Index type: FAISS L2")
    print(f"Storage location: {kb_path}")
    print(f"\nSample captions:")
    for i in range(3):
        print(f"  {i+1}. {captions_list[i][:80]}...")
    
    print("\n" + "="*80)
    return captions_list, embeddings_array, kb_path


if __name__ == "__main__":
    captions_list, embeddings_array, kb_path = build_caption_knowledge_base()
    print("\n✅ Caption knowledge base building complete!")
