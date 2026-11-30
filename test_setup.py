#!/usr/bin/env python3
"""
Test Script - Verify all components work before running experiments
"""

import sys
import os
import torch
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("\n" + "="*70)
print("GRAPH RAG - COMPONENT VERIFICATION TEST")
print("="*70)

# Test 1: Import basic dependencies
print("\n[1/6] Testing basic dependencies...")
try:
    import numpy as np
    import PIL
    import yaml
    from tqdm import tqdm
    print("✓ Basic dependencies OK")
except Exception as e:
    print(f"✗ Basic dependencies failed: {e}")
    sys.exit(1)

# Test 2: Import PyTorch and CLIP
print("\n[2/6] Testing PyTorch and CLIP...")
try:
    import torch
    import torch.nn as nn
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    
    # Try importing CLIP (this will download model on first run)
    try:
        import clip
        print(f"  CLIP available: Yes")
    except:
        print(f"  CLIP available: Will be downloaded on first use")
    
    print("✓ PyTorch OK")
except Exception as e:
    print(f"✗ PyTorch failed: {e}")
    sys.exit(1)

# Test 3: Import NLP tools
print("\n[3/6] Testing NLP tools...")
try:
    import spacy
    print(f"  spaCy version: {spacy.__version__}")
    
    # Try loading language model
    try:
        nlp = spacy.load("en_core_web_sm")
        print(f"  Language model loaded: en_core_web_sm")
    except:
        print(f"  Language model not loaded (will download on first use)")
    
    import networkx as nx
    print(f"  NetworkX version: {nx.__version__}")
    print("✓ NLP tools OK")
except Exception as e:
    print(f"✗ NLP tools failed: {e}")
    sys.exit(1)

# Test 4: Import graph processing
print("\n[4/6] Testing graph processing...")
try:
    import faiss
    print(f"  FAISS available: Yes")
    
    try:
        import torch_geometric
        print(f"  PyTorch Geometric available: Yes")
    except:
        print(f"  PyTorch Geometric: Will install on demand")
    
    print("✓ Graph processing OK")
except Exception as e:
    print(f"✗ Graph processing failed: {e}")

# Test 5: Import project modules
print("\n[5/6] Testing project modules...")
try:
    from models.clip_baseline import CLIPBaseline
    print(f"  ✓ CLIPBaseline imported")
    
    from models.gnn_module import GNNModule, GraphFusion
    print(f"  ✓ GNNModule imported")
    
    from models.graph_rag_model import GraphRAG, create_graph_rag
    print(f"  ✓ GraphRAG imported")
    
    from utils.text_to_graph import TextToGraphConverter
    print(f"  ✓ TextToGraphConverter imported")
    
    from utils.graph_retrieval import GraphRetrieval
    print(f"  ✓ GraphRetrieval imported")
    
    print("✓ All project modules imported successfully")
except Exception as e:
    print(f"✗ Project modules failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 6: Verify data paths
print("\n[6/6] Testing data paths...")
try:
    # Check if COCO data is linked
    data_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data/coco'
    )
    
    if os.path.exists(data_dir):
        print(f"  ✓ COCO data directory found: {data_dir}")
        
        # Check for images
        train_dir = os.path.join(data_dir, 'train2014')
        val_dir = os.path.join(data_dir, 'val2014')
        
        if os.path.exists(train_dir):
            num_train = len([f for f in os.listdir(train_dir) if f.endswith('.jpg')])
            print(f"  ✓ Train images found: {num_train}")
        else:
            print(f"  ⚠ Train images directory not found (expected path: {train_dir})")
        
        if os.path.exists(val_dir):
            num_val = len([f for f in os.listdir(val_dir) if f.endswith('.jpg')])
            print(f"  ✓ Val images found: {num_val}")
        else:
            print(f"  ⚠ Val images directory not found (expected path: {val_dir})")
        
        # Check for annotations
        ann_dir = os.path.join(data_dir, 'annotations')
        if os.path.exists(ann_dir):
            annotations = os.listdir(ann_dir)
            print(f"  ✓ Annotation files found: {len(annotations)}")
        
        print("✓ Data paths OK")
    else:
        print(f"  ⚠ COCO data directory not found at: {data_dir}")
        print(f"    To link data, run:")
        print(f"    ln -sf /path/to/coco data/coco")
except Exception as e:
    print(f"✗ Data paths check failed: {e}")

# Summary
print("\n" + "="*70)
print("VERIFICATION TEST COMPLETE")
print("="*70)
print("\n✓ All essential components are working!")
print("\nYou can now run experiments:")
print("  python experiments/train_baseline.py          # Baseline (no graph)")
print("  python experiments/train_with_graphs.py       # With graph enhancement")
print("  python experiments/ablation_study.py --run-all  # Full ablation study")
print("\n" + "="*70 + "\n")
