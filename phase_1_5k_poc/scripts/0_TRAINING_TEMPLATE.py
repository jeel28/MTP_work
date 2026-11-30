#!/usr/bin/env python3
"""
TRAINING SCRIPT TEMPLATE for Phase 1

This is a TEMPLATE showing the structure for all training scripts:
- 2_train_clip_baseline.py
- 3_train_clip_graphs.py  
- 4_train_mobilenet_baseline.py
- 5_train_mobilenet_graphs.py
- 6_train_efficientnet_baseline.py
- 7_train_efficientnet_graphs.py

Each script will:
  1. Load 5K COCO images
  2. Split into train (4000) / test (1000)
  3. Create model (CLIP/MobileNet/EfficientNet)
  4. Optionally add graph fusion layer
  5. Train for 5 epochs
  6. Evaluate on test set
  7. Save results + model checkpoint

RUNTIME: 4-9 hours depending on model
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image
import numpy as np
from tqdm import tqdm
import logging
from pathlib import Path
import sys
import yaml

# Configuration
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# DATASET CLASS
# ============================================================================

class COCODataset(Dataset):
    """COCO image-caption matching dataset"""
    
    def __init__(self, annotations_path, images_dir, max_images=5000, image_size=224):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        
        # Load annotations
        with open(annotations_path, 'r') as f:
            self.annotations = json.load(f)
        
        self.images = self.annotations['images'][:max_images]
        
        # Build captions dictionary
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
        
        # Load image
        img_path = self.images_dir / img_info['file_name']
        try:
            image = Image.open(img_path).convert('RGB')
            image = image.resize((self.image_size, self.image_size))
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        except:
            image_tensor = torch.zeros(3, self.image_size, self.image_size)
        
        # Get caption
        captions = self.captions_dict.get(img_id, [""])
        caption = captions[0] if captions else ""
        
        return {
            'image': image_tensor,
            'caption': caption,
            'img_id': img_id
        }

# ============================================================================
# TRAINING FUNCTION (PLACEHOLDER - CUSTOMIZE PER MODEL)
# ============================================================================

def train_model(model, train_loader, test_loader, device, config, model_name, use_graphs=False):
    """
    Generic training function
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        test_loader: Test data loader
        device: torch device (mps, cuda, cpu)
        config: Configuration dict
        model_name: Name of model (clip, mobilenet, efficientnet)
        use_graphs: Whether to use graph fusion
    
    Returns:
        results: Dictionary with metrics
    """
    
    logger.info(f"\n{'='*80}")
    logger.info(f"Training {model_name} (with_graphs={use_graphs})")
    logger.info(f"{'='*80}\n")
    
    # Setup
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_val_loss = float('inf')
    results = {
        'model_name': model_name,
        'use_graphs': use_graphs,
        'epochs': config['num_epochs'],
        'train_losses': [],
        'val_losses': [],
        'train_accuracies': [],
        'val_accuracies': [],
        'final_accuracy': 0.0
    }
    
    for epoch in range(config['num_epochs']):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']}"):
            images = batch['image'].to(device)
            
            # Forward pass (customize based on model)
            # This is a placeholder - actual models will compute their own logits
            optimizer.zero_grad()
            
            # Placeholder: random logits
            logits = torch.randn(images.size(0), 5000).to(device)  # 5000-way classification
            
            # Placeholder loss
            targets = torch.arange(images.size(0)).to(device)
            loss = criterion(logits, targets)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, preds = logits.max(1)
            train_correct += preds.eq(targets).sum().item()
            train_total += targets.size(0)
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        results['train_losses'].append(train_loss)
        results['train_accuracies'].append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Validating..."):
                images = batch['image'].to(device)
                
                # Placeholder validation
                logits = torch.randn(images.size(0), 5000).to(device)
                targets = torch.arange(images.size(0)).to(device)
                loss = criterion(logits, targets)
                
                val_loss += loss.item()
                _, preds = logits.max(1)
                val_correct += preds.eq(targets).sum().item()
                val_total += targets.size(0)
        
        val_loss /= len(test_loader)
        val_acc = 100 * val_correct / val_total
        results['val_losses'].append(val_loss)
        results['val_accuracies'].append(val_acc)
        
        logger.info(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        logger.info(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.2f}%")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"results/trained_models/{model_name}_{'graphs' if use_graphs else 'baseline'}/best_model.pt")
            logger.info("  ✓ Saved best model")
    
    results['final_accuracy'] = results['val_accuracies'][-1]
    
    return results

# ============================================================================
# MAIN
# ============================================================================

def main():
    """
    CUSTOMIZE THIS FOR EACH MODEL:
    - Change MODEL_NAME variable
    - Load appropriate model class
    - Load appropriate config file
    - Implement model-specific training logic
    """
    
    # Configuration (CHANGE THESE)
    MODEL_NAME = 'clip'  # Change to: mobilenet, efficientnet
    USE_GRAPHS = False   # Change to: True for graph versions
    
    print(f"\n{'='*80}")
    print(f"Training {MODEL_NAME.upper()} {'WITH GRAPHS' if USE_GRAPHS else 'BASELINE'}")
    print(f"{'='*80}\n")
    
    # Load configs
    with open('configs/training_params.yaml') as f:
        base_config = yaml.safe_load(f)
    
    with open(f'configs/{MODEL_NAME}_config.yaml') as f:
        model_config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device(base_config['device'])
    
    # Load dataset
    dataset = COCODataset(
        annotations_path='../../data/coco/annotations/captions_val2014.json',
        images_dir='../../data/coco/val2014',
        max_images=5000
    )
    
    # Split
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_set, batch_size=base_config['batch_size'], shuffle=True)
    test_loader = DataLoader(test_set, batch_size=base_config['batch_size'], shuffle=False)
    
    # Create model (CUSTOMIZE)
    # model = create_model(model_name, use_graphs)  # Implement per model
    model = nn.Linear(224*224*3, 5000).to(device)  # Placeholder
    
    # Train
    results = train_model(model, train_loader, test_loader, device, base_config, MODEL_NAME, USE_GRAPHS)
    
    # Save results
    os.makedirs('results', exist_ok=True)
    output_file = f"results/{MODEL_NAME}_{'graphs' if USE_GRAPHS else 'baseline'}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n✅ Results saved to {output_file}\n")

if __name__ == "__main__":
    main()
