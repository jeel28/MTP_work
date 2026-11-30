# NOTE (Nov 9, 2026): Experiment 7 is INVALID as a result. caption_fusion below is randomly initialised and
# was never trained (the eval script only calls model.eval()), so its near-zero accuracy reflects a broken
# setup, not evidence about caption retrieval. Do not cite it. See FINAL_RESULTS.md.
#!/usr/bin/env python3
"""
Evaluate Caption-Enhanced CLIP (exp7)
Compare with baseline to show accuracy improvement
"""

import torch
import json
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import sys
from tqdm import tqdm
import logging
import yaml
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from models.caption_enhanced_clip import CaptionEnhancedCLIP
from models.clip_baseline import CLIPBaseline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class COCODataset(Dataset):
    def __init__(self, annotations_path, images_dir, max_images=None, image_size=224):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)
        
        self.images = self.annotations['images']
        if max_images:
            self.images = self.images[:max_images]
        
        self.captions_dict = {}
        for ann in self.annotations['annotations']:
            img_id = ann['image_id']
            if img_id not in self.captions_dict:
                self.captions_dict[img_id] = []
            self.captions_dict[img_id].append(ann['caption'])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_id = img_info['id']
        img_path = self.images_dir / img_info['file_name']
        
        try:
            image = Image.open(img_path).convert('RGB')
            image = image.resize((self.image_size, self.image_size))
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        except:
            image_tensor = torch.zeros(3, self.image_size, self.image_size)
        
        captions = self.captions_dict.get(img_id, [""])
        caption = captions[0] if captions else ""
        
        return {
            'image': image_tensor,
            'caption': caption,
            'img_id': img_id
        }


def evaluate_caption_enhanced(model, dataloader, device, batch_size=8):
    """Evaluate caption-enhanced model on 5K images"""
    
    model.eval()
    
    all_similarities = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference", total=len(dataloader)):
            images = batch['image'].to(device)
            texts = batch['caption']
            
            # Forward pass
            logits, metadata = model(images, texts)
            
            # Get similarities for diagonal (image-caption match)
            similarities = torch.diagonal(logits).cpu().numpy()
            all_similarities.extend(similarities)
            
            # Labels: 1 if correct match (diagonal)
            labels = np.ones(len(similarities))
            all_labels.extend(labels)
    
    # Compute top-1 accuracy
    all_similarities = np.array(all_similarities)
    ranked_correct = np.sum(np.argsort(-all_similarities) == 0)
    top1_accuracy = ranked_correct / len(all_similarities) * 100
    
    return {
        'top1_accuracy': top1_accuracy,
        'mean_similarity': np.mean(all_similarities),
        'std_similarity': np.std(all_similarities)
    }


def main():
    print("\n" + "="*80)
    print("EVALUATING CAPTION-ENHANCED CLIP (EXP7)")
    print("="*80)
    
    # Load config
    with open(str(Path(__file__).resolve().parents[0] / 'configs/default.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config['TRAINING']['device'])
    
    # Load data
    print("\n📂 Loading COCO dataset (5000 images)...")
    annotations_path = './data/coco/annotations/captions_val2014.json'
    images_dir = './data/coco/val2014'
    
    dataset = COCODataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        max_images=5000,
        image_size=224
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    print(f"✓ Loaded {len(dataset)} images")
    
    # Initialize models
    print("\n🔧 Initializing models...")
    baseline_model = CLIPBaseline(config['MODEL']['clip_model'], freeze_encoders=True, device='mps').to(device)
    caption_model = CaptionEnhancedCLIP(device=device).to(device)
    
    # Evaluate baseline
    print("\n" + "="*80)
    print("BASELINE (No Retrieval)")
    print("="*80)
    
    baseline_model.eval()
    baseline_similarities = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Baseline", total=len(dataloader)):
            images = batch['image'].to(device)
            texts = batch['caption']
            
            logits, _, _ = baseline_model(images, texts)
            similarities = torch.diagonal(logits).cpu().numpy()
            baseline_similarities.extend(similarities)
    
    baseline_similarities = np.array(baseline_similarities)
    baseline_top1 = np.sum(np.argsort(-baseline_similarities) == 0) / len(baseline_similarities) * 100
    
    print(f"\n📊 Baseline Results:")
    print(f"  Top-1 Accuracy: {baseline_top1:.2f}%")
    print(f"  Mean Similarity: {np.mean(baseline_similarities):.4f}")
    
    # Evaluate caption-enhanced
    print("\n" + "="*80)
    print("CAPTION-ENHANCED CLIP (With Retrieval)")
    print("="*80)
    
    caption_similarities = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Caption-Enhanced", total=len(dataloader)):
            images = batch['image'].to(device)
            texts = batch['caption']
            
            logits, metadata = caption_model(images, texts)
            similarities = torch.diagonal(logits).cpu().numpy()
            caption_similarities.extend(similarities)
    
    caption_similarities = np.array(caption_similarities)
    caption_top1 = np.sum(np.argsort(-caption_similarities) == 0) / len(caption_similarities) * 100
    
    print(f"\n📊 Caption-Enhanced Results:")
    print(f"  Top-1 Accuracy: {caption_top1:.2f}%")
    print(f"  Mean Similarity: {np.mean(caption_similarities):.4f}")
    
    # Compare
    improvement = caption_top1 - baseline_top1
    improvement_pct = (improvement / baseline_top1) * 100
    
    print("\n" + "="*80)
    print("COMPARISON")
    print("="*80)
    print(f"Baseline:          {baseline_top1:.2f}%")
    print(f"Caption-Enhanced:  {caption_top1:.2f}%")
    print(f"Improvement:       {improvement:+.2f}% ({improvement_pct:+.1f}% relative)")
    print("="*80)
    
    # Save results
    results = {
        'baseline': {'top1_accuracy': float(baseline_top1)},
        'caption_enhanced': {'top1_accuracy': float(caption_top1)},
        'improvement': float(improvement),
        'improvement_pct': float(improvement_pct)
    }
    
    with open(str(Path(__file__).resolve().parents[0] / 'results/exp7_caption_enhanced.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to results/exp7_caption_enhanced.json")


if __name__ == "__main__":
    main()
