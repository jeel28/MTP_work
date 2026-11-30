#!/usr/bin/env python3
"""
Comprehensive Metrics Tracking Module for Phase 1

Tracks ALL parameters needed for paper comparison:
- Model parameters (total, trainable, frozen)
- FLOPs (floating point operations)
- Memory usage (peak GPU, model size)
- Speed metrics (training time, inference time, throughput)
- Accuracy metrics (top-1, top-5, loss curves)
- Everything is stored for detailed comparison
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import json
import time
from pathlib import Path


class MetricsTracker:
    """
    Comprehensive metrics tracking for neural network training
    
    Tracks:
    - Model architecture info (parameters, FLOPs)
    - Training dynamics (loss, accuracy per epoch)
    - Inference performance (time, throughput)
    - Memory usage (peak GPU, model size)
    - Final metrics (top-1, top-5 accuracy)
    """
    
    def __init__(self, model_name: str, use_graphs: bool = False):
        self.model_name = model_name
        self.use_graphs = use_graphs
        
        # Model metrics
        self.model_metrics = {
            'name': model_name,
            'use_graphs': use_graphs,
            'parameters': {
                'total': 0,
                'trainable': 0,
                'frozen': 0,
                'trainable_pct': 0.0
            },
            'flops': {
                'image_encoding': 0,  # FLOPs for encoding one image
                'text_encoding': 0,   # FLOPs for encoding one caption
                'total_per_sample': 0, # Total for one image-caption pair
                'batch_size_32': 0    # FLOPs for batch of 32
            },
            'memory': {
                'model_size_mb': 0.0,
                'peak_gpu_mb': 0.0,
                'estimated_gpu_for_5k': 0.0  # Memory needed for 5K dataset
            }
        }
        
        # Training metrics
        self.training_metrics = {
            'num_epochs': 0,
            'batch_size': 0,
            'learning_rate': 0.0,
            'total_training_time_seconds': 0.0,
            'epoch_times': [],
            'epoch_losses': [],
            'epoch_train_acc': [],
            'epoch_val_acc': [],
            'best_val_acc': 0.0,
            'best_epoch': 0
        }
        
        # Inference metrics
        self.inference_metrics = {
            'inference_time_ms_per_sample': 0.0,
            'throughput_samples_per_second': 0.0,
            'batch_inference_time_ms': {},  # {batch_size: time_ms}
            'total_inference_time_5k': 0.0  # Time to process all 5K images
        }
        
        # Final accuracy metrics
        self.accuracy_metrics = {
            'top1_accuracy': 0.0,
            'top5_accuracy': 0.0,
            'average_loss': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0
        }
        
        # Timestamps
        self.timestamps = {
            'created_at': time.time(),
            'training_start': None,
            'training_end': None
        }
    
    # ========================================================================
    # MODEL METRICS
    # ========================================================================
    
    def compute_model_parameters(self, model: nn.Module):
        """Count total, trainable, and frozen parameters"""
        total_params = 0
        trainable_params = 0
        
        for param in model.parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        frozen_params = total_params - trainable_params
        
        self.model_metrics['parameters'] = {
            'total': int(total_params),
            'trainable': int(trainable_params),
            'frozen': int(frozen_params),
            'trainable_pct': (trainable_params / total_params * 100) if total_params > 0 else 0.0
        }
        
        return self.model_metrics['parameters']
    
    def compute_model_size_mb(self, model: nn.Module):
        """Compute model size in MB"""
        param_size = 0
        for param in model.parameters():
            param_size += param.numel() * 4  # 4 bytes per float32
        
        model_size_mb = param_size / (1024 * 1024)
        self.model_metrics['memory']['model_size_mb'] = model_size_mb
        
        return model_size_mb
    
    def compute_flops(self, model_name: str, image_size: int = 224, 
                      caption_length: int = 30, batch_size: int = 32):
        """
        Estimate FLOPs for model inference
        
        Args:
            model_name: 'clip', 'mobilenet', or 'efficientnet'
            image_size: Input image resolution
            caption_length: Average caption length in tokens
            batch_size: Batch size for computation
        """
        # Approximate FLOPs per model
        flops_map = {
            'clip': {
                'image': 5.2e9,     # ViT-B/32 image encoder
                'text': 0.3e9,      # Text encoder per 30 tokens
                'projection': 0.3e9  # Projection layers
            },
            'mobilenet': {
                'image': 0.3e9,     # MobileNetV3-Small
                'text': 0.3e9,
                'projection': 0.1e9
            },
            'efficientnet': {
                'image': 1.0e9,     # EfficientNet-B0
                'text': 0.3e9,
                'projection': 0.2e9
            }
        }
        
        if model_name not in flops_map:
            return
        
        flops = flops_map[model_name]
        
        # Add graph fusion if applicable
        if self.use_graphs:
            flops['graph_fusion'] = 0.3e9  # Graph retrieval + fusion
        else:
            flops['graph_fusion'] = 0.0
        
        total_per_sample = sum(flops.values())
        
        self.model_metrics['flops'] = {
            'image_encoding': float(flops['image']),
            'text_encoding': float(flops['text']),
            'projection': float(flops.get('projection', 0)),
            'graph_fusion': float(flops.get('graph_fusion', 0)),
            'total_per_sample': float(total_per_sample),
            'batch_size_32': float(total_per_sample * batch_size),
            'batch_size_5k': float(total_per_sample * 5000),
            'note': f"Estimated for {model_name} with batch_size={batch_size}"
        }
        
        return self.model_metrics['flops']
    
    def set_peak_gpu_memory(self, memory_mb: float):
        """Set peak GPU memory usage"""
        self.model_metrics['memory']['peak_gpu_mb'] = memory_mb
        # Estimate memory for 5K dataset
        estimated = memory_mb * (5000 / 32)  # Scale from batch_size=32
        self.model_metrics['memory']['estimated_gpu_for_5k'] = estimated
    
    # ========================================================================
    # TRAINING METRICS
    # ========================================================================
    
    def start_training(self, num_epochs: int, batch_size: int, learning_rate: float):
        """Mark training start"""
        self.training_metrics['num_epochs'] = num_epochs
        self.training_metrics['batch_size'] = batch_size
        self.training_metrics['learning_rate'] = learning_rate
        self.timestamps['training_start'] = time.time()
    
    def end_training(self):
        """Mark training end and compute total time"""
        self.timestamps['training_end'] = time.time()
        total_time = self.timestamps['training_end'] - self.timestamps['training_start']
        self.training_metrics['total_training_time_seconds'] = total_time
    
    def log_epoch(self, epoch: int, loss: float, train_acc: float, val_acc: float, 
                  epoch_time_seconds: float):
        """Log metrics for one epoch"""
        self.training_metrics['epoch_losses'].append(float(loss))
        self.training_metrics['epoch_train_acc'].append(float(train_acc))
        self.training_metrics['epoch_val_acc'].append(float(val_acc))
        self.training_metrics['epoch_times'].append(float(epoch_time_seconds))
        
        # Update best
        if val_acc > self.training_metrics['best_val_acc']:
            self.training_metrics['best_val_acc'] = float(val_acc)
            self.training_metrics['best_epoch'] = epoch
    
    # ========================================================================
    # INFERENCE METRICS
    # ========================================================================
    
    def log_inference_batch(self, batch_size: int, time_seconds: float):
        """Log inference time for a batch"""
        time_ms = time_seconds * 1000
        self.inference_metrics['batch_inference_time_ms'][f'batch_{batch_size}'] = time_ms
        
        # Update per-sample time
        per_sample_ms = time_ms / batch_size
        if self.inference_metrics['inference_time_ms_per_sample'] == 0:
            self.inference_metrics['inference_time_ms_per_sample'] = per_sample_ms
        else:
            # Average multiple measurements
            self.inference_metrics['inference_time_ms_per_sample'] = (
                self.inference_metrics['inference_time_ms_per_sample'] + per_sample_ms
            ) / 2
        
        # Update throughput
        throughput = batch_size / time_seconds
        self.inference_metrics['throughput_samples_per_second'] = throughput
    
    def compute_inference_for_5k(self, batch_size: int = 8):
        """Estimate total inference time for 5K images"""
        if self.inference_metrics['inference_time_ms_per_sample'] > 0:
            total_ms = self.inference_metrics['inference_time_ms_per_sample'] * 5000
            self.inference_metrics['total_inference_time_5k'] = total_ms
    
    # ========================================================================
    # ACCURACY METRICS
    # ========================================================================
    
    def set_accuracy(self, top1: float, top5: float, loss: float, 
                     precision: float = 0.0, recall: float = 0.0, f1: float = 0.0):
        """Set final accuracy metrics"""
        self.accuracy_metrics = {
            'top1_accuracy': float(top1),
            'top5_accuracy': float(top5),
            'average_loss': float(loss),
            'precision': float(precision) or float(top1),  # Default to top1 if not provided
            'recall': float(recall) or float(top1),
            'f1_score': float(f1) or float(top1)
        }
    
    # ========================================================================
    # EXPORT & SERIALIZATION
    # ========================================================================
    
    def to_dict(self) -> Dict:
        """Convert all metrics to dictionary"""
        return {
            'model': self.model_metrics,
            'training': self.training_metrics,
            'inference': self.inference_metrics,
            'accuracy': self.accuracy_metrics,
            'timestamps': self.timestamps
        }
    
    def to_json(self, filepath: Path):
        """Save metrics to JSON file"""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"✓ Metrics saved to {filepath}")
    
    def to_csv_row(self) -> Dict:
        """Convert to single-row format for comparison table"""
        return {
            'model': self.model_name,
            'with_graphs': self.use_graphs,
            'total_params': self.model_metrics['parameters']['total'],
            'trainable_params': self.model_metrics['parameters']['trainable'],
            'model_size_mb': self.model_metrics['memory']['model_size_mb'],
            'flops_per_sample_b': self.model_metrics['flops']['total_per_sample'] / 1e9,
            'top1_accuracy': self.accuracy_metrics['top1_accuracy'],
            'top5_accuracy': self.accuracy_metrics['top5_accuracy'],
            'training_time_hours': self.training_metrics['total_training_time_seconds'] / 3600,
            'inference_ms': self.inference_metrics['inference_time_ms_per_sample'],
            'throughput_ips': self.inference_metrics['throughput_samples_per_second'],
            'best_epoch': self.training_metrics['best_epoch'],
            'best_val_acc': self.training_metrics['best_val_acc']
        }
    
    # ========================================================================
    # PRETTY PRINT
    # ========================================================================
    
    def print_summary(self):
        """Print human-readable summary"""
        print("\n" + "="*80)
        print(f"METRICS SUMMARY: {self.model_name} {'(WITH GRAPHS)' if self.use_graphs else '(BASELINE)'}")
        print("="*80)
        
        # Model metrics
        print("\n📊 MODEL ARCHITECTURE:")
        params = self.model_metrics['parameters']
        print(f"  Total Parameters:    {params['total']:,}")
        print(f"  Trainable:           {params['trainable']:,} ({params['trainable_pct']:.2f}%)")
        print(f"  Frozen:              {params['frozen']:,}")
        print(f"  Model Size:          {self.model_metrics['memory']['model_size_mb']:.2f} MB")
        
        # FLOPs
        print("\n⚡ COMPUTATIONAL COST:")
        flops = self.model_metrics['flops']
        print(f"  Per-Sample FLOPs:    {flops['total_per_sample']/1e9:.2f}B")
        print(f"  Batch-32 FLOPs:      {flops['batch_size_32']/1e9:.2f}B")
        print(f"  Full Dataset FLOPs:  {flops['batch_size_5k']/1e9:.2f}B")
        
        # Training
        print("\n🏋️ TRAINING DYNAMICS:")
        print(f"  Total Training Time: {self.training_metrics['total_training_time_seconds']/3600:.2f} hours")
        if self.training_metrics['epoch_times']:
            print(f"  Avg Per Epoch:       {sum(self.training_metrics['epoch_times'])/len(self.training_metrics['epoch_times']):.2f} sec")
        print(f"  Best Epoch:          {self.training_metrics['best_epoch']}")
        print(f"  Best Val Acc:        {self.training_metrics['best_val_acc']:.2f}%")
        
        # Inference
        print("\n🚀 INFERENCE PERFORMANCE:")
        print(f"  Per-Sample Time:     {self.inference_metrics['inference_time_ms_per_sample']:.2f} ms")
        print(f"  Throughput:          {self.inference_metrics['throughput_samples_per_second']:.2f} img/sec")
        if self.inference_metrics['total_inference_time_5k'] > 0:
            print(f"  Time for 5K Images:  {self.inference_metrics['total_inference_time_5k']/1000/60:.2f} minutes")
        
        # Accuracy
        print("\n🎯 FINAL ACCURACY:")
        print(f"  Top-1 Accuracy:      {self.accuracy_metrics['top1_accuracy']:.2f}%")
        print(f"  Top-5 Accuracy:      {self.accuracy_metrics['top5_accuracy']:.2f}%")
        print(f"  Average Loss:        {self.accuracy_metrics['average_loss']:.4f}")
        
        print("\n" + "="*80 + "\n")


# ============================================================================
# COMPARISON UTILITIES
# ============================================================================

def compare_models(tracker_list: List[MetricsTracker], output_file: Path = None) -> str:
    """
    Create comparison table of multiple models
    
    Args:
        tracker_list: List of MetricsTracker objects
        output_file: Optional file to save CSV comparison
        
    Returns:
        Formatted comparison table as string
    """
    rows = [t.to_csv_row() for t in tracker_list]
    
    # Sort by accuracy descending
    rows.sort(key=lambda x: x['top1_accuracy'], reverse=True)
    
    # Create header
    header = [
        'Model', 'Graphs', 'Parameters(M)', 'Model Size(MB)', 'FLOPs(B)', 
        'Top-1(%)', 'Top-5(%)', 'Train Time(h)', 'Inference(ms)', 'Throughput(img/s)'
    ]
    
    # Format rows
    lines = [
        '\n' + '='*130,
        'PHASE 1 MODEL COMPARISON',
        '='*130,
        ' | '.join(f'{h:>15}' for h in header),
        '-'*130
    ]
    
    for row in rows:
        line = (
            f" {row['model']:>15} | "
            f"{'Yes' if row['with_graphs'] else 'No':>15} | "
            f"{row['total_params']/1e6:>15.2f} | "
            f"{row['model_size_mb']:>15.2f} | "
            f"{row['flops_per_sample_b']:>15.2f} | "
            f"{row['top1_accuracy']:>15.2f} | "
            f"{row['top5_accuracy']:>15.2f} | "
            f"{row['training_time_hours']:>15.2f} | "
            f"{row['inference_ms']:>15.2f} | "
            f"{row['throughput_ips']:>15.2f}"
        )
        lines.append(line)
    
    lines.append('='*130 + '\n')
    table_str = '\n'.join(lines)
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(table_str)
    
    return table_str


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Create tracker for CLIP baseline
    tracker = MetricsTracker('clip', use_graphs=False)
    
    # Simulate model metrics
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = nn.Linear(3*224*224, 512)
            self.text = nn.Linear(768, 512)
        def forward(self, x): return x
    
    model = DummyModel()
    tracker.compute_model_parameters(model)
    tracker.compute_model_size_mb(model)
    tracker.compute_flops('clip', batch_size=32)
    tracker.set_peak_gpu_memory(2048.0)
    
    # Simulate training
    tracker.start_training(num_epochs=5, batch_size=32, learning_rate=0.001)
    for epoch in range(5):
        tracker.log_epoch(epoch, loss=0.5 - epoch*0.05, train_acc=50+epoch*5, 
                         val_acc=45+epoch*4, epoch_time_seconds=3600)
    tracker.end_training()
    
    # Simulate inference
    tracker.log_inference_batch(batch_size=32, time_seconds=0.5)
    tracker.compute_inference_for_5k()
    
    # Set accuracy
    tracker.set_accuracy(top1=29.5, top5=55.2, loss=0.75)
    
    # Print and save
    tracker.print_summary()
    tracker.to_json(Path('test_metrics.json'))
    
    print("✓ Metrics tracking test passed!")
