#!/usr/bin/env python3
"""
Script 2: Train CLIP Baseline (No Graphs) on 5K COCO Images

WHAT THIS SCRIPT DOES:
  1. Loads 5K COCO images and captions
  2. Splits into 4000 train / 1000 test
  3. Creates CLIP model from scratch
  4. Trains for 5 epochs with contrastive loss
  5. Tracks ALL metrics: parameters, FLOPs, accuracy, time, etc.
  6. Saves model checkpoint and comprehensive results

METRICS TRACKED:
  ✓ Model parameters (total, trainable, frozen)
  ✓ Model size (MB)
  ✓ FLOPs per sample and for full dataset
  ✓ Memory usage (peak GPU, estimated)
  ✓ Training time (total and per epoch)
  ✓ Accuracy (top-1, top-5)
  ✓ Loss curves (per epoch)
  ✓ Inference time and throughput

EXPECTED RUNTIME: ~8 hours on GPU
EXPECTED ACCURACY: 28-32% (5000-way matching)
"""

import os
import sys
import math
import argparse
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image
import numpy as np
from tqdm import tqdm
import logging
import yaml
from collections import defaultdict

# Add parent directory (phase_1_5k_poc) for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import our modules
from models.clip_scratch import CLIPScratch, count_parameters, get_model_size_mb
from models.contrastive_loss import ContrastiveLoss
from models.metrics_tracker import MetricsTracker

# ============================================================================
# LOGGING SETUP
# ============================================================================

os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/clip_baseline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# DATASET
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
        self.captions_dict = defaultdict(list)
        for ann in self.annotations['annotations']:
            img_id = ann['image_id']
            self.captions_dict[img_id].append(ann['caption'])
        
        # Build tokenizer (simple: split and index)
        self._build_vocab()
    
    def _build_vocab(self):
        """Build simple vocabulary from captions"""
        self.vocab = {'<pad>': 0, '<eos>': 1}
        word_idx = 2
        
        for captions in self.captions_dict.values():
            for caption in captions:
                for word in caption.lower().split():
                    # Simple word normalization
                    word = ''.join(c for c in word if c.isalnum())
                    if word and word not in self.vocab:
                        self.vocab[word] = word_idx
                        word_idx += 1
        
        logger.info(f"Vocabulary size: {len(self.vocab)}")
    
    def tokenize(self, text, max_len=30):
        """Simple tokenization"""
        tokens = []
        for word in text.lower().split():
            word = ''.join(c for c in word if c.isalnum())
            if word in self.vocab:
                tokens.append(self.vocab[word])
        
        # Pad or truncate
        if len(tokens) < max_len:
            tokens = tokens + [self.vocab['<pad>']] * (max_len - len(tokens))
        else:
            tokens = tokens[:max_len]
        
        return tokens
    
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
        except Exception as e:
            logger.warning(f"Failed to load image {img_path}: {e}")
            image_tensor = torch.zeros(3, self.image_size, self.image_size)
        
        # Get caption
        captions = self.captions_dict[img_id]
        caption = captions[0] if captions else ""
        
        # Tokenize
        input_ids = torch.tensor(self.tokenize(caption), dtype=torch.long)
        attention_mask = (input_ids != self.vocab['<pad>']).long()
        
        return {
            'image': image_tensor,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'img_id': img_id,
            'caption': caption
        }

# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, dataloader, optimizer, loss_fn, device, metrics_tracker, scheduler=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_correct = 0
    all_total = 0
    epoch_start = time.time()
    
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training")):
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits, embeds = model(images, input_ids, attention_mask)
        
        # Compute loss
        loss = loss_fn(embeds['image_embeds'], embeds['text_embeds'])
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item()
        
        # Accuracy (top-1 on diagonal)
        preds = torch.argmax(logits, dim=1)
        targets = torch.arange(logits.size(0), device=device)
        correct = (preds == targets).sum().item()
        all_correct += correct
        all_total += logits.size(0)
    
    epoch_time = time.time() - epoch_start
    avg_loss = total_loss / len(dataloader)
    avg_acc = 100 * all_correct / all_total
    
    return avg_loss, avg_acc, epoch_time

def evaluate(model, dataloader, loss_fn, device, metrics_tracker):
    """Evaluate on the full test set: N-way image->text retrieval (N = test set size)"""
    model.eval()
    img_list, txt_list = [], []
    inference_times = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            start_time = time.time()
            logits, embeds = model(images, input_ids, attention_mask)
            inference_times.append(time.time() - start_time)
            
            img_list.append(embeds['image_embeds'].detach().cpu())
            txt_list.append(embeds['text_embeds'].detach().cpu())
    
    img_e = torch.cat(img_list, dim=0)
    txt_e = torch.cat(txt_list, dim=0)
    n = img_e.size(0)
    
    sim = img_e @ txt_e.T
    targets = torch.arange(n)
    
    top1_acc = (sim.argmax(dim=1) == targets).float().mean().item() * 100
    k = min(5, n)
    top5_idx = sim.topk(k, dim=1).indices
    top5_acc = (top5_idx == targets.unsqueeze(1)).any(dim=1).float().mean().item() * 100
    
    val_loss = loss_fn(img_e, txt_e).item()
    avg_inference_time = np.mean(inference_times) if inference_times else 0
    
    return val_loss, top1_acc, top5_acc, avg_inference_time

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*80)
    print("SCRIPT 2: TRAIN CLIP BASELINE (NO GRAPHS)")
    print("="*80 + "\n")
    
    # Configuration
    with open('configs/training_params.yaml') as f:
        config = yaml.safe_load(f)
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=None)
    args = ap.parse_args()
    if args.epochs:
        config['num_epochs'] = args.epochs
    
    device = torch.device(config['device'])
    logger.info(f"Device: {device}")
    
    # ====================================================================
    # STEP 1: LOAD DATASET
    # ====================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Loading Dataset")
    logger.info("="*80)
    
    dataset = COCODataset(
        annotations_path=str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco/annotations/captions_val2014.json'),
        images_dir=str(Path(__file__).resolve().parents[3] / 'clip_models/data/coco/val2014'),
        max_images=5000
    )
    logger.info(f"✓ Loaded {len(dataset)} images")
    
    # Split
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(
        train_set, batch_size=config['batch_size'], shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_set, batch_size=config['batch_size'], shuffle=False, num_workers=0
    )
    
    logger.info(f"  Train samples: {len(train_set)}")
    logger.info(f"  Test samples:  {len(test_set)}")
    
    # ====================================================================
    # STEP 2: CREATE MODEL
    # ====================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 2: Creating Model")
    logger.info("="*80)
    
    model = CLIPScratch(
        image_size=224,
        image_hidden_dim=768,
        text_hidden_dim=512,
        embedding_dim=512,
        vision_layers=12,
        vision_heads=12,
        text_layers=12,
        text_heads=8,
        temperature=0.07,
        vocab_size=len(dataset.vocab)
    ).to(device)
    
    logger.info(f"✓ Model created")
    
    # Create metrics tracker
    metrics_tracker = MetricsTracker('clip', use_graphs=False)
    
    # Compute and log model metrics
    total, trainable, frozen = count_parameters(model)
    metrics_tracker.compute_model_parameters(model)
    metrics_tracker.compute_model_size_mb(model)
    metrics_tracker.compute_flops('clip', batch_size=config['batch_size'])
    
    logger.info(f"  Total parameters:    {total:,}")
    logger.info(f"  Trainable:           {trainable:,} ({trainable/total*100:.2f}%)")
    logger.info(f"  Model size:          {get_model_size_mb(model):.2f} MB")
    logger.info(f"  FLOPs per sample:    {metrics_tracker.model_metrics['flops']['total_per_sample']/1e9:.2f}B")
    
    # ====================================================================
    # STEP 3: SETUP TRAINING
    # ====================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Setup Training")
    logger.info("="*80)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Linear warmup then cosine decay, stepped per iteration
    steps_per_epoch = len(train_loader)
    total_steps = config['num_epochs'] * steps_per_epoch
    warmup_steps = config['warmup_epochs'] * steps_per_epoch
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    loss_fn = ContrastiveLoss(temperature=0.07)
    
    logger.info(f"  Optimizer:    AdamW + warmup/cosine (lr={config['learning_rate']})")
    logger.info(f"  Loss:         Contrastive (InfoNCE)")
    logger.info(f"  Epochs:       {config['num_epochs']}")
    logger.info(f"  Batch size:   {config['batch_size']}")
    
    # ====================================================================
    # STEP 4: TRAIN
    # ====================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Training")
    logger.info("="*80 + "\n")
    
    metrics_tracker.start_training(
        num_epochs=config['num_epochs'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate']
    )
    
    best_val_acc = 0
    best_model_path = Path('results/trained_models/clip_baseline/best_model.pt')
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(config['num_epochs']):
        logger.info(f"\n--- Epoch {epoch+1}/{config['num_epochs']} ---")
        
        # Train
        train_loss, train_acc, epoch_time = train_epoch(
            model, train_loader, optimizer, loss_fn, device, metrics_tracker, scheduler
        )
        logger.info(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        logger.info(f"  Time: {epoch_time:.2f}s ({epoch_time/60:.2f}min)")
        
        # Evaluate
        val_loss, top1_acc, top5_acc, inference_time = evaluate(
            model, test_loader, loss_fn, device, metrics_tracker
        )
        logger.info(f"  Val Loss: {val_loss:.4f}, Top-1: {top1_acc:.2f}%, Top-5: {top5_acc:.2f}%")
        logger.info(f"  Inference time: {inference_time*1000:.2f}ms per sample")
        
        # Log to metrics
        metrics_tracker.log_epoch(epoch, val_loss, train_acc, top1_acc, epoch_time)
        metrics_tracker.log_inference_batch(config['batch_size'], inference_time * config['batch_size'])
        
        # Save best model
        if top1_acc > best_val_acc:
            best_val_acc = top1_acc
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"  ✓ Saved best model (Top-1: {top1_acc:.2f}%)")
    
    metrics_tracker.end_training()
    metrics_tracker.set_accuracy(top1=top1_acc, top5=top5_acc, loss=val_loss)
    metrics_tracker.compute_inference_for_5k(batch_size=config['batch_size'])
    
    # ====================================================================
    # STEP 5: SAVE RESULTS
    # ====================================================================
    logger.info("\n" + "="*80)
    logger.info("STEP 5: Saving Results")
    logger.info("="*80 + "\n")
    
    results_file = Path('results/clip_baseline.json')
    results_file.parent.mkdir(parents=True, exist_ok=True)
    
    metrics_tracker.to_json(results_file)
    metrics_tracker.print_summary()
    
    logger.info(f"✅ Training complete!")
    logger.info(f"   Results saved to: {results_file}")
    logger.info(f"   Model saved to:   {best_model_path}")
    logger.info("\n→ Next: Run script 3_train_clip_graphs.py\n")

if __name__ == "__main__":
    main()
