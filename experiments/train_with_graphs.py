"""
Graph RAG Training Script (Experiments 2-6)
Trains CLIP model WITH graph enhancement on COCO dataset
"""

import sys
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import logging
from pathlib import Path
import yaml
import time
from PIL import Image
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.graph_rag_model import GraphRAG
from utils.text_to_graph import TextToGraphConverter
from utils.graph_retrieval import GraphRetrieval

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class COCODataset(Dataset):
    """COCO Dataset for image-text matching"""
    
    def __init__(self, 
                 annotations_path: str,
                 images_dir: str,
                 max_images: int = 500,
                 image_size: int = 224):
        """
        Args:
            annotations_path: Path to captions_train2014.json
            images_dir: Path to train2014 images directory
            max_images: Maximum number of images to use
            image_size: Size to resize images to
        """
        self.images_dir = images_dir
        self.image_size = image_size
        self.image_captions = []
        self.image_ids = []
        
        # Load annotations
        with open(annotations_path, 'r') as f:
            data = json.load(f)
        
        # Build image-caption pairs
        image_id_to_captions = {}
        for annotation in data['annotations']:
            image_id = annotation['image_id']
            caption = annotation['caption']
            if image_id not in image_id_to_captions:
                image_id_to_captions[image_id] = []
            image_id_to_captions[image_id].append(caption)
        
        # Create dataset
        count = 0
        for image_info in data['images']:
            if count >= max_images:
                break
            
            image_id = image_info['id']
            if image_id not in image_id_to_captions:
                continue
            
            # Get image filename
            filename = image_info['file_name']
            image_path = os.path.join(self.images_dir, filename)
            
            if not os.path.exists(image_path):
                continue
            
            # Use first caption
            caption = image_id_to_captions[image_id][0]
            
            self.image_captions.append((image_path, caption))
            self.image_ids.append(image_id)
            count += 1
        
        logger.info(f"Loaded {len(self.image_captions)} images from COCO")
    
    def __len__(self):
        return len(self.image_captions)
    
    def __getitem__(self, idx):
        image_path, caption = self.image_captions[idx]
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image = image.resize((self.image_size, self.image_size))
            image_array = np.array(image) / 255.0  # Normalize to [0, 1]
            image_tensor = torch.from_numpy(image_array).float().permute(2, 0, 1)
            
            return {
                'image': image_tensor,
                'caption': caption,
                'image_id': self.image_ids[idx]
            }
        except Exception as e:
            logger.warning(f"Error loading image {image_path}: {e}")
            # Return dummy data
            return {
                'image': torch.randn(3, self.image_size, self.image_size),
                'caption': 'a photo',
                'image_id': 0
            }


def train_epoch(model, dataloader, optimizer, device, use_graph=True):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc='Training')
    for batch in progress_bar:
        images = batch['image'].to(device)
        captions = batch['caption']
        
        # Forward pass
        try:
            logits, embeddings = model(images, captions, use_graph=use_graph)
            
            # Compute loss
            loss = model.compute_loss(logits)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            progress_bar.set_postfix({'loss': loss.item()})
        except Exception as e:
            logger.warning(f"Error in batch: {e}")
            continue
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    return avg_loss


def evaluate(model, dataloader, device, use_graph=True):
    """Evaluate model"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            images = batch['image'].to(device)
            captions = batch['caption']
            
            try:
                logits, embeddings = model(images, captions, use_graph=use_graph)
                loss = model.compute_loss(logits)
                total_loss += loss.item()
                num_batches += 1
            except Exception as e:
                logger.warning(f"Error in eval batch: {e}")
                continue
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    return avg_loss


def train_with_graphs(config_path: str = None, 
                      experiment_name: str = "exp5_full_rag",
                      num_retrieved_graphs: int = 3,
                      use_graph: bool = True):
    """Train Graph RAG model with graph enhancement"""
    
    # Load config
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'configs/default.yaml'
        )
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device(config['TRAINING']['device'])
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Starting {experiment_name} (With Graph RAG)")
    logger.info(f"{'='*60}")
    logger.info(f"Device: {device}")
    logger.info(f"Batch Size: {config['TRAINING']['batch_size']}")
    logger.info(f"Learning Rate: {config['TRAINING']['learning_rate']}")
    logger.info(f"Epochs: {config['TRAINING']['num_epochs']}")
    logger.info(f"Use Graph: {use_graph}")
    logger.info(f"Num Retrieved Graphs: {num_retrieved_graphs}")
    
    # Create dataset and dataloader
    logger.info("\nLoading COCO dataset...")
    annotations_path = os.path.join(
        config['DATASET']['annotations_dir'],
        'captions_train2014.json'
    )
    images_dir = os.path.join(config['DATASET']['images_dir'], 'train2014')
    
    if not os.path.exists(images_dir):
        logger.error(f"Images directory not found: {images_dir}")
        logger.error("Please extract COCO images first:")
        logger.error(f"  cd {os.path.dirname(images_dir)}")
        logger.error("  unzip -q train2014.zip")
        return
    
    dataset = COCODataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        max_images=config['DATASET']['num_images'],
        image_size=224
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['TRAINING']['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )
    
    # Create model
    logger.info("\nCreating model...")
    model = GraphRAG(
        clip_model=config['MODEL']['clip_model'],
        embedding_dim=config['MODEL']['embedding_dim'],
        gnn_hidden_dim=config['MODEL']['gnn']['hidden_dim'],
        gnn_layers=config['MODEL']['gnn']['num_layers'],
        num_heads=config['MODEL']['gnn']['num_heads'],
        use_graph_retrieval=use_graph,
        num_retrieved_graphs=num_retrieved_graphs,
        device=str(device)
    ).to(device)
    
    # Build knowledge base if using graphs
    if use_graph:
        logger.info("\nBuilding knowledge base from captions...")
        try:
            captions = [item['caption'] for item in dataset.image_captions]
            model.build_graph_knowledge_base(captions[:100])  # Use first 100 for speed
            logger.info("✓ Knowledge base built successfully")
        except Exception as e:
            logger.warning(f"Could not build knowledge base: {e}")
            logger.warning("Continuing without graph knowledge base...")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['TRAINING']['learning_rate'],
        weight_decay=config['TRAINING']['weight_decay']
    )
    
    # Training loop
    logger.info("\nStarting training loop...")
    best_loss = float('inf')
    
    results = {
        'experiment': experiment_name,
        'use_graph': use_graph,
        'num_retrieved_graphs': num_retrieved_graphs,
        'epochs': [],
        'train_losses': [],
        'val_losses': [],
    }
    
    start_time = time.time()
    
    for epoch in range(config['TRAINING']['num_epochs']):
        logger.info(f"\n{'─'*60}")
        logger.info(f"Epoch {epoch + 1}/{config['TRAINING']['num_epochs']}")
        logger.info(f"{'─'*60}")
        
        # Train
        train_loss = train_epoch(model, dataloader, optimizer, device, use_graph=use_graph)
        logger.info(f"Train Loss: {train_loss:.6f}")
        
        # Evaluate
        val_loss = evaluate(model, dataloader, device, use_graph=use_graph)
        logger.info(f"Val Loss: {val_loss:.6f}")
        
        results['epochs'].append(epoch + 1)
        results['train_losses'].append(train_loss)
        results['val_losses'].append(val_loss)
        
        # Save checkpoint if best
        if val_loss < best_loss:
            best_loss = val_loss
            checkpoint_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'checkpoints'
            )
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f'{experiment_name}_best.pth')
            model.save_checkpoint(checkpoint_path)
            logger.info(f"✓ Best model saved to {checkpoint_path}")
    
    elapsed_time = time.time() - start_time
    logger.info(f"\n{'='*60}")
    logger.info(f"Training completed!")
    logger.info(f"Total time: {elapsed_time/60:.2f} minutes")
    logger.info(f"Best validation loss: {best_loss:.6f}")
    logger.info(f"{'='*60}\n")
    
    # Save results
    results_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'results'
    )
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f'{experiment_name}_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {results_path}")
    
    return model, results


if __name__ == "__main__":
    model, results = train_with_graphs()
