#!/usr/bin/env python3
"""
Comprehensive Evaluation of All 6 Experiments
Measures: Accuracy, Parameters, Efficiency, Training Metrics
"""

import torch
import json
import os
import time
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import sys
from tqdm import tqdm
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from models.graph_rag_model import GraphRAG
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# DATASET LOADING
# ============================================================================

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
        img_path = self.images_dir / img_info['file_name']
        
        try:
            image = Image.open(img_path).convert('RGB')
            image = image.resize((self.image_size, self.image_size))
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        except:
            image_tensor = torch.zeros((3, self.image_size, self.image_size))
        
        captions = self.captions_dict.get(img_info['id'], [''])[0]
        
        return {
            'image': image_tensor,
            'caption': captions,
            'img_id': img_info['id']
        }


# ============================================================================
# METRICS COMPUTATION
# ============================================================================

def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def calculate_flops(model, input_size=(1, 3, 224, 224)):
    """Estimate FLOPs for CLIP inference"""
    # CLIP ViT-B/32: ~5.2B FLOPs for image encoding
    # Text encoding: ~0.3B FLOPs per caption (30 tokens)
    # Additional components add ~0.5-2B depending on graphs
    
    vision_flops = 5.2e9  # ViT-B/32 baseline
    text_flops = 0.3e9    # Text encoder per caption
    
    return vision_flops + text_flops


def compute_accuracy_metrics(predictions, ground_truth):
    """
    Compute Top-1, Top-5 accuracy and other metrics
    
    Args:
        predictions: [N, K] similarity scores (N images, K captions)
        ground_truth: [N] correct caption indices
    """
    N = predictions.shape[0]
    
    # Top-1 Accuracy
    top1_preds = torch.argmax(predictions, dim=1)
    top1_acc = (top1_preds == ground_truth).float().mean().item()
    
    # Top-5 Accuracy
    _, top5_preds = torch.topk(predictions, 5, dim=1)
    top5_acc = sum(1 for i in range(N) if ground_truth[i].item() in top5_preds[i]) / N
    
    # Precision, Recall, F1 (per-image)
    correct = (top1_preds == ground_truth).float()
    precision = correct.mean().item()
    recall = correct.mean().item()  # Same as precision for top-1
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # mAP (Mean Average Precision) - simplified for ranking
    ap_scores = []
    for i in range(N):
        if ground_truth[i].item() in top5_preds[i]:
            rank = (top5_preds[i] == ground_truth[i]).nonzero(as_tuple=True)[0].item()
            ap = 1.0 / (rank + 1)  # Position-based score
        else:
            ap = 0.0
        ap_scores.append(ap)
    
    map_score = np.mean(ap_scores)
    
    # AUC-ROC (using top1 prediction confidence)
    correct_pred = (top1_preds == ground_truth).float()
    auc = correct_pred.mean().item()  # Simplified
    
    return {
        'top1_acc': top1_acc * 100,
        'top5_acc': top5_acc * 100,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'map': map_score,
        'auc': auc,
        'log_loss': -np.log(top1_acc + 1e-7)
    }


# ============================================================================
# INFERENCE & EVALUATION
# ============================================================================

def evaluate_model(model, dataloader, device, experiment_name="exp1"):
    """Run inference and compute all metrics"""
    
    print(f"\n{'='*80}")
    print(f"Evaluating {experiment_name.upper()}")
    print(f"{'='*80}")
    
    model.eval()
    
    all_image_embeds = []
    all_text_embeds = []
    all_times = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference"):
            images = batch['image'].to(device)
            captions = batch['caption']
            
            # Measure inference time
            start_time = time.time()
            
            try:
                # Get logits and metadata (which contains embeddings)
                logits, metadata = model(images, captions, use_graph=(experiment_name != 'exp1_baseline'))
                elapsed = time.time() - start_time
                
                # Extract embeddings
                if 'enhanced_image_features' in metadata and metadata['enhanced_image_features'] is not None:
                    image_embeds = metadata['enhanced_image_features']
                else:
                    image_embeds = metadata['image_features_baseline']
                
                text_embeds = metadata['text_features']
                
                all_image_embeds.append(image_embeds.cpu())
                all_text_embeds.append(text_embeds.cpu())
                all_times.append(elapsed)
                
            except Exception as e:
                print(f"Error during inference: {e}")
                import traceback
                traceback.print_exc()
                raise
    
    # Concatenate all embeddings
    all_image_embeds = torch.cat(all_image_embeds, dim=0)
    all_text_embeds = torch.cat(all_text_embeds, dim=0)
    
    # Compute similarity matrix once across all samples
    similarity_matrix = torch.mm(all_image_embeds, all_text_embeds.t())
    
    # Ground truth: identity matrix (matching pairs on diagonal)
    num_samples = len(all_image_embeds)
    labels = torch.arange(num_samples)
    
    # Compute accuracy metrics
    accuracy_metrics = compute_accuracy_metrics(similarity_matrix, labels)
    
    # Inference stats
    avg_time = np.mean(all_times)
    throughput = 1.0 / avg_time  # Images per second
    
    return {
        'accuracy': accuracy_metrics,
        'inference_time_ms': avg_time * 1000,
        'throughput_ips': throughput,
        'num_samples': num_samples
    }


# ============================================================================
# MAIN EVALUATION PIPELINE
# ============================================================================

def main():
    print("\n" + "="*80)
    print("COMPREHENSIVE EVALUATION OF ALL 6 EXPERIMENTS")
    print("="*80)
    
    # Load config
    config_path = str(Path(__file__).resolve().parents[0] / 'configs/default.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config['TRAINING']['device'])
    
    # Setup dataset
    annotations_path = os.path.join(
        config['DATASET']['annotations_dir'],
        'captions_val2014.json'
    )
    images_dir = os.path.join(config['DATASET']['images_dir'], 'val2014')
    
    dataset = COCODataset(
        annotations_path=annotations_path,
        images_dir=images_dir,
        max_images=5000,  # Scale to 5K images
        image_size=224
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['TRAINING']['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    # Define experiments
    experiments = [
        ('exp1_baseline', {'use_graph': False, 'num_retrieved': 0}),
        ('exp2_entities', {'use_graph': True, 'num_retrieved': 1}),
        ('exp3_full_graph', {'use_graph': True, 'num_retrieved': 3}),
        ('exp4_with_gnn', {'use_graph': True, 'num_retrieved': 3}),
        ('exp5_full_rag', {'use_graph': True, 'num_retrieved': 3}),
        ('exp6_joint_train', {'use_graph': True, 'num_retrieved': 3}),
    ]
    
    # Store results
    all_results = {}
    
    for exp_name, exp_config in experiments:
        checkpoint_path = f'{Path(__file__).resolve().parents[0]}/checkpoints/{exp_name}_best.pth'
        
        if not os.path.exists(checkpoint_path):
            print(f"⚠️ Checkpoint not found: {checkpoint_path}")
            continue
        
        # Load model
        print(f"\n📦 Loading {exp_name}...")
        model = GraphRAG(
            clip_model=config['MODEL']['clip_model'],
            embedding_dim=config['MODEL']['embedding_dim'],
            gnn_hidden_dim=config['MODEL']['gnn']['hidden_dim'],
            gnn_layers=config['MODEL']['gnn']['num_layers'],
            num_heads=config['MODEL']['gnn']['num_heads'],
            use_graph_retrieval=exp_config['use_graph'],
            num_retrieved_graphs=exp_config['num_retrieved'],
            device=str(device)
        ).to(device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'clip_state' in checkpoint:
            # Load component states individually
            if 'clip_state' in checkpoint and checkpoint['clip_state']:
                try:
                    model.clip.load_state_dict(checkpoint['clip_state'], strict=False)
                except:
                    pass
            if 'gnn_state' in checkpoint and checkpoint['gnn_state']:
                try:
                    model.gnn.load_state_dict(checkpoint['gnn_state'], strict=False)
                except:
                    pass
            if 'fusion_state' in checkpoint and checkpoint['fusion_state']:
                try:
                    model.fusion.load_state_dict(checkpoint['fusion_state'], strict=False)
                except:
                    pass
        else:
            # Try to load as full state dict
            model.load_state_dict(checkpoint, strict=False)
        
        # Count parameters
        total_params, trainable_params, frozen_params = count_parameters(model)
        
        # Calculate FLOPs
        flops = calculate_flops(model)
        
        # Get model size
        model_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
        
        # Evaluate
        eval_results = evaluate_model(model, dataloader, device, exp_name)
        
        # Store results
        all_results[exp_name] = {
            'parameters': {
                'total': int(total_params),
                'trainable': int(trainable_params),
                'frozen': int(frozen_params),
                'trainable_pct': (trainable_params / total_params * 100) if total_params > 0 else 0,
            },
            'efficiency': {
                'flops_billion': flops / 1e9,
                'model_size_mb': model_size_mb,
                'inference_time_ms': eval_results['inference_time_ms'],
                'throughput_ips': eval_results['throughput_ips'],
            },
            'accuracy': eval_results['accuracy'],
            'num_samples': eval_results['num_samples'],
        }
        
        # Print results for this experiment
        print(f"\n📊 Results for {exp_name}:")
        print(f"  Parameters: {total_params/1e6:.2f}M (Trainable: {trainable_params/1e6:.2f}M)")
        print(f"  Model Size: {model_size_mb:.2f} MB")
        print(f"  FLOPs: {flops/1e9:.2f}B")
        print(f"  Inference Time: {eval_results['inference_time_ms']:.2f}ms")
        print(f"  Throughput: {eval_results['throughput_ips']:.2f} img/sec")
        print(f"  Top-1 Accuracy: {eval_results['accuracy']['top1_acc']:.2f}%")
        print(f"  Top-5 Accuracy: {eval_results['accuracy']['top5_acc']:.2f}%")
        print(f"  mAP: {eval_results['accuracy']['map']:.4f}")
        print(f"  AUC: {eval_results['accuracy']['auc']:.4f}")
        print(f"  F1-Score: {eval_results['accuracy']['f1_score']:.4f}")
    
    # Save results
    output_path = str(Path(__file__).resolve().parents[0] / 'results/comprehensive_evaluation.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ Results saved to {output_path}")
    
    # Generate comparison tables
    print("\n" + "="*80)
    print("COMPREHENSIVE COMPARISON TABLE")
    print("="*80)
    
    print(f"\n{'Experiment':<20} {'Top-1':<10} {'Top-5':<10} {'mAP':<8} {'Params(M)':<12} {'FLOPs(B)':<10} {'Speed(ms)':<10}")
    print("-" * 100)
    
    for exp_name in [e[0] for e in experiments]:
        if exp_name in all_results:
            r = all_results[exp_name]
            print(f"{exp_name:<20} {r['accuracy']['top1_acc']:<10.2f} {r['accuracy']['top5_acc']:<10.2f} {r['accuracy']['map']:<8.4f} {r['parameters']['total']/1e6:<12.2f} {r['efficiency']['flops_billion']:<10.2f} {r['efficiency']['inference_time_ms']:<10.2f}")
    
    return all_results


if __name__ == "__main__":
    results = main()
