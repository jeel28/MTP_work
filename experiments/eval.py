"""
Evaluation Script
Evaluates trained models and generates metrics
"""

import sys
import os
import json
import torch
from pathlib import Path
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.graph_rag_model import GraphRAG

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def evaluate_checkpoint(checkpoint_path: str, device: str = "cpu"):
    """
    Evaluate a trained checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint .pth file
        device: Device to evaluate on
    
    Returns:
        Dictionary with evaluation metrics
    """
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluating checkpoint: {checkpoint_path}")
    logger.info(f"{'='*60}")
    
    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    # Load model
    device = torch.device(device)
    model = GraphRAG(device=str(device)).to(device)
    
    try:
        model.load_checkpoint(checkpoint_path)
        logger.info("✓ Checkpoint loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return None
    
    # Get model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    metrics = {
        'checkpoint_path': checkpoint_path,
        'device': str(device),
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 ** 2),  # Approximate for float32
    }
    
    logger.info(f"Total Parameters: {total_params:,.0f}")
    logger.info(f"Trainable Parameters: {trainable_params:,.0f}")
    logger.info(f"Model Size: {metrics['model_size_mb']:.2f} MB")
    
    return metrics


def generate_results_summary(results_dir: str = None):
    """
    Generate summary of all experiment results
    
    Args:
        results_dir: Directory containing results JSON files
    """
    
    if results_dir is None:
        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'results'
        )
    
    logger.info(f"\n{'='*70}")
    logger.info("EXPERIMENT RESULTS SUMMARY")
    logger.info(f"{'='*70}")
    
    results_files = list(Path(results_dir).glob('*_results.json'))
    
    if not results_files:
        logger.warning(f"No results files found in {results_dir}")
        return
    
    all_results = []
    
    for results_file in sorted(results_files):
        try:
            with open(results_file, 'r') as f:
                results = json.load(f)
                all_results.append((results_file.stem, results))
                logger.info(f"\n✓ Loaded: {results_file.stem}")
        except Exception as e:
            logger.warning(f"Failed to load {results_file}: {e}")
    
    # Print summary
    logger.info(f"\n{'─'*70}")
    logger.info("Training Loss Summary")
    logger.info(f"{'─'*70}")
    
    for name, results in all_results:
        if 'train_losses' in results and results['train_losses']:
            final_loss = results['train_losses'][-1]
            logger.info(f"{name:<30} Final Loss: {final_loss:.6f}")
    
    logger.info(f"{'='*70}\n")
    
    return all_results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained models')
    parser.add_argument('--checkpoint', type=str, help='Path to checkpoint to evaluate')
    parser.add_argument('--summary', action='store_true', help='Generate results summary')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use (cpu/cuda/mps)')
    
    args = parser.parse_args()
    
    if args.checkpoint:
        metrics = evaluate_checkpoint(args.checkpoint, device=args.device)
        if metrics:
            logger.info(json.dumps(metrics, indent=2))
    
    if args.summary:
        generate_results_summary()
    
    if not args.checkpoint and not args.summary:
        logger.info("Usage: python eval.py [--checkpoint PATH] [--summary] [--device DEVICE]")


if __name__ == "__main__":
    main()
