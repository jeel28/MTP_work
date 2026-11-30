#!/usr/bin/env python3
"""
Build Knowledge Base
Extracts knowledge graphs from COCO captions and populates the retrieval index
"""

import json
import os
import sys
import logging
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from utils.text_to_graph import TextToGraphConverter
from utils.graph_retrieval import GraphRetrieval
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config():
    """Load configuration"""
    config_path = str(Path(__file__).resolve().parents[0] / 'configs/default.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def build_knowledge_base():
    """Build knowledge base from COCO captions"""
    
    print("\n" + "="*80)
    print("BUILDING KNOWLEDGE BASE FROM COCO CAPTIONS (CLIP-ALIGNED EMBEDDINGS)")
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
    
    # Initialize CLIP baseline to get text encoder
    print("\n🔧 Initializing CLIP encoder for semantic graph embeddings...")
    from models.clip_baseline import CLIPBaseline
    clip_baseline = CLIPBaseline(config['MODEL']['clip_model'], freeze_encoders=True, device='mps')
    clip_encoder = clip_baseline  # We'll use its encode_text method
    
    # Initialize text-to-graph converter
    print("🔧 Initializing Text-to-Graph converter...")
    converter = TextToGraphConverter()
    
    # Initialize graph retrieval WITH CLIP ENCODER
    print("🔧 Initializing Graph Retrieval with CLIP-aligned embeddings...")
    retrieval = GraphRetrieval(embedding_dim=512, use_gpu=False, clip_encoder=clip_encoder)
    
    # Extract unique captions and convert to graphs
    print("\n📊 Extracting graphs from captions...")
    unique_captions = {}
    for ann in coco_data['annotations']:
        caption = ann['caption'].strip()
        if caption not in unique_captions:
            unique_captions[caption] = True
    
    print(f"📍 Found {len(unique_captions)} unique captions")
    
    graphs = []
    failed_count = 0
    
    for i, caption in enumerate(list(unique_captions.keys())[:5000]):  # Limit to 5000 for speed
        try:
            graph = converter.text_to_graph_dict(caption)
            # Accept graphs with nodes (edges may be empty for simple captions)
            if graph and graph.get('nodes') and len(graph.get('nodes', [])) > 0:
                graphs.append(graph)
            
            if (i + 1) % 500 == 0:
                print(f"  ✓ Processed {i + 1} captions ({len(graphs)} graphs extracted)")
        except Exception as e:
            failed_count += 1
            if failed_count % 100 == 0:
                logger.debug(f"Failed to convert caption: {e}")
    
    print(f"✓ Extracted {len(graphs)} graphs from {len(unique_captions)} captions")
    print(f"  Conversion success rate: {len(graphs)/len(unique_captions)*100:.1f}%")
    
    # Add graphs to retrieval system
    print("\n🔍 Populating knowledge base with CLIP-aligned embeddings...")
    retrieval.add_graphs(graphs)
    
    # Save knowledge base
    kb_path = str(Path(__file__).resolve().parents[0] / 'data/knowledge_base.pkl')
    os.makedirs(os.path.dirname(kb_path), exist_ok=True)
    
    print(f"\n💾 Saving knowledge base to {kb_path}...")
    with open(kb_path, 'wb') as f:
        pickle.dump({
            'graph_db': retrieval.graph_db,
            'embeddings': retrieval.embeddings,
            'num_graphs': len(retrieval.graph_db),
            'embedding_type': 'CLIP-aligned'
        }, f)
    
    print(f"✓ Knowledge base saved: {len(retrieval.graph_db)} graphs with CLIP-aligned embeddings")
    
    # Print statistics
    print("\n" + "="*80)
    print("KNOWLEDGE BASE STATISTICS")
    print("="*80)
    print(f"Total graphs: {len(retrieval.graph_db)}")
    print(f"Embeddings type: CLIP-aligned (semantic)")
    print(f"Embeddings dimension: {retrieval.embedding_dim}")
    print(f"Index type: FAISS L2")
    print(f"Storage location: {kb_path}")
    
    if retrieval.graph_db:
        node_counts = []
        edge_counts = []
        for graph in retrieval.graph_db:
            node_counts.append(len(graph.get('nodes', [])))
            edge_counts.append(len(graph.get('edges', [])))
        
        print(f"\nGraph Statistics:")
        print(f"  Avg nodes per graph: {sum(node_counts)/len(node_counts):.1f}")
        print(f"  Avg edges per graph: {sum(edge_counts)/len(edge_counts):.1f}")
        print(f"  Max nodes: {max(node_counts) if node_counts else 0}")
        print(f"  Max edges: {max(edge_counts) if edge_counts else 0}")
    else:
        print("\n⚠️ No graphs extracted.")
    
    return retrieval, kb_path

if __name__ == "__main__":
    retrieval, kb_path = build_knowledge_base()
    print("\n✅ Knowledge base building complete!")
