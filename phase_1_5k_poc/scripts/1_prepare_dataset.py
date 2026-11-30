#!/usr/bin/env python3
"""
Script 1: Prepare 5K COCO Dataset for Phase 1

WHAT THIS SCRIPT DOES:
  1. Verifies COCO data exists on disk
  2. Loads first 5000 images from val2014 split
  3. Checks all images can be loaded and preprocessed
  4. Validates caption availability
  5. Saves dataset metadata to results/5k_dataset_info.json

EXPECTED INPUT:
  - COCO dataset at: data/coco/val2014/
  - Annotations at: data/coco/annotations/captions_val2014.json

EXPECTED OUTPUT:
  - results/5k_dataset_info.json (metadata)
  - Ready to proceed to script 2

RUNTIME: ~2-3 minutes
"""

import os
import json
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
from collections import defaultdict

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_ROOT = str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco')
ANNOTATIONS_FILE = os.path.join(DATA_ROOT, 'annotations', 'captions_val2014.json')
IMAGES_DIR = os.path.join(DATA_ROOT, 'val2014')
NUM_IMAGES = 5000
IMAGE_SIZE = 224

OUTPUT_DIR = './results'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, '5k_dataset_info.json')

# ============================================================================
# MAIN SCRIPT
# ============================================================================

def main():
    print("\n" + "="*80)
    print("SCRIPT 1: PREPARE 5K DATASET")
    print("="*80)
    
    # Step 1: Verify paths exist
    print("\n✓ Checking paths...")
    if not os.path.exists(DATA_ROOT):
        print(f"❌ ERROR: {DATA_ROOT} not found!")
        print(f"   Please ensure COCO data is at: {DATA_ROOT}")
        sys.exit(1)
    
    if not os.path.exists(ANNOTATIONS_FILE):
        print(f"❌ ERROR: {ANNOTATIONS_FILE} not found!")
        sys.exit(1)
    
    if not os.path.exists(IMAGES_DIR):
        print(f"❌ ERROR: {IMAGES_DIR} not found!")
        sys.exit(1)
    
    print(f"  ✓ DATA_ROOT: {DATA_ROOT}")
    print(f"  ✓ ANNOTATIONS: {ANNOTATIONS_FILE}")
    print(f"  ✓ IMAGES_DIR: {IMAGES_DIR}")
    
    # Step 2: Load annotations
    print(f"\n✓ Loading annotations...")
    with open(ANNOTATIONS_FILE, 'r') as f:
        annotations_data = json.load(f)
    
    images_list = annotations_data['images']
    print(f"  Total images in val2014: {len(images_list)}")
    
    # Limit to 5000
    images_list = images_list[:NUM_IMAGES]
    print(f"  Using first {len(images_list)} images for Phase 1")
    
    # Build captions dict
    captions_dict = defaultdict(list)
    for ann in annotations_data['annotations']:
        img_id = ann['image_id']
        captions_dict[img_id].append(ann['caption'])
    
    print(f"  Total captions available: {len(captions_dict)}")
    
    # Step 3: Validate images can be loaded
    print(f"\n✓ Validating {len(images_list)} images...")
    valid_count = 0
    invalid_images = []
    
    for idx, img_info in enumerate(tqdm(images_list, desc="Validation")):
        img_path = os.path.join(IMAGES_DIR, img_info['file_name'])
        
        try:
            # Try to load image
            image = Image.open(img_path).convert('RGB')
            image_array = np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE)))
            
            # Check captions
            img_id = img_info['id']
            if img_id not in captions_dict or len(captions_dict[img_id]) == 0:
                invalid_images.append((img_path, "No captions"))
                continue
            
            valid_count += 1
            
        except Exception as e:
            invalid_images.append((img_path, str(e)))
    
    print(f"  ✓ Valid images: {valid_count}/{len(images_list)}")
    
    if invalid_images:
        print(f"  ⚠ Invalid images: {len(invalid_images)}")
        for path, error in invalid_images[:5]:
            print(f"    - {path}: {error}")
    
    # Step 4: Compute statistics
    print(f"\n✓ Computing dataset statistics...")
    
    caption_count = sum(len(captions_dict[img['id']]) for img in images_list)
    unique_captions = len(set(
        cap for captions in [captions_dict[img['id']] for img in images_list]
        for cap in captions
    ))
    
    # Sample caption lengths
    caption_lengths = []
    for img in images_list:
        img_id = img['id']
        if img_id in captions_dict:
            for cap in captions_dict[img_id]:
                caption_lengths.append(len(cap.split()))
    
    # Step 5: Save metadata
    print(f"\n✓ Saving metadata to {OUTPUT_FILE}...")
    
    metadata = {
        'num_images': valid_count,
        'num_captions': caption_count,
        'num_unique_captions': unique_captions,
        'image_size': IMAGE_SIZE,
        'split': 'val2014',
        'caption_stats': {
            'avg_length': float(np.mean(caption_lengths)),
            'min_length': int(np.min(caption_lengths)),
            'max_length': int(np.max(caption_lengths)),
            'std_length': float(np.std(caption_lengths))
        },
        'split_info': {
            'total': valid_count,
            'train': int(valid_count * 0.8),
            'test': int(valid_count * 0.2)
        }
    }
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Step 6: Print summary
    print("\n" + "="*80)
    print("DATASET PREPARED SUCCESSFULLY")
    print("="*80)
    print(f"\n📊 Dataset Statistics:")
    print(f"  Images:             {metadata['num_images']}")
    print(f"  Total captions:     {metadata['num_captions']}")
    print(f"  Unique captions:    {metadata['num_unique_captions']}")
    print(f"  Train/Test split:   {metadata['split_info']['train']}/{metadata['split_info']['test']}")
    print(f"\n📝 Caption Statistics:")
    print(f"  Avg length:         {metadata['caption_stats']['avg_length']:.1f} words")
    print(f"  Length range:       {metadata['caption_stats']['min_length']}-{metadata['caption_stats']['max_length']} words")
    print(f"\n✅ Output saved to: {OUTPUT_FILE}")
    print("\n→ Next: Run script 2_train_clip_baseline.py")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
