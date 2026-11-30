# NOTE (Nov 9, 2026): Experiment 7 is INVALID as a result. caption_fusion below is randomly initialised and
# was never trained (the eval script only calls model.eval()), so its near-zero accuracy reflects a broken
# setup, not evidence about caption retrieval. Do not cite it. See FINAL_RESULTS.md.
#!/usr/bin/env python3
"""
Experiment 7: Caption-Based Retrieval
Uses COCO captions instead of graphs for semantic retrieval
Expected improvement: 29% → 33-35%
"""

import torch
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple
import logging
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.clip_baseline import CLIPBaseline
from utils.caption_retrieval import CaptionRetrieval

logger = logging.getLogger(__name__)


class CaptionEnhancedCLIP(nn.Module):
    """
    CLIP with caption-based semantic retrieval
    
    Pipeline:
    1. Encode image with CLIP
    2. Retrieve top-3 similar captions from KB
    3. Encode retrieved captions
    4. Fuse caption features with image features
    5. Compute logits
    """
    
    def __init__(self, clip_model: str = 'openai/clip-vit-base-patch32', device: str = 'mps'):
        super().__init__()
        
        self.device = device
        self.embedding_dim = 512
        
        # CLIP baseline
        logger.info("Initializing CLIP baseline...")
        self.clip = CLIPBaseline(clip_model, freeze_encoders=True, device=device)
        
        # Caption retrieval
        logger.info("Initializing caption retrieval...")
        self.caption_retrieval = CaptionRetrieval(embedding_dim=512, use_gpu=False)
        
        # Load caption KB
        caption_kb_path = str(Path(__file__).resolve().parents[1] / 'data/caption_kb.pkl')
        self.caption_retrieval.load_from_file(caption_kb_path)
        
        # Fusion layer: combine image + captions
        self.caption_fusion = nn.Sequential(
            nn.Linear(512 * 2, 512),  # image [512] + caption_avg [512] → 512
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        logger.info("✓ CaptionEnhancedCLIP initialized")
    
    def forward(self, images: torch.Tensor, texts: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass with caption-based semantic retrieval
        
        Args:
            images: [B, 3, 224, 224] batch of images
            texts: [B] list of text labels
            
        Returns:
            logits: [B, B] similarity matrix
            metadata: Dictionary with intermediate results
        """
        batch_size = images.size(0)
        
        # Step 1: CLIP encoding
        logits_baseline, image_features, text_features = self.clip(images, texts)
        
        # Step 2: Caption-based enhancement
        enhanced_image_features = []
        retrieved_captions_list = []
        
        for b in range(batch_size):
            img_feat = image_features[b]  # [512]
            
            # Retrieve top-3 similar captions
            retrieved = self.caption_retrieval.retrieve(
                img_feat.cpu().detach().numpy(),
                k=3
            )
            retrieved_captions_list.append(retrieved)
            
            if retrieved:
                # Encode retrieved captions
                caption_texts = [cap for cap, _ in retrieved]
                with torch.no_grad():
                    caption_embeddings = self.clip.encode_text(caption_texts)  # [3, 512]
                
                # Average caption embeddings
                caption_avg = caption_embeddings.mean(dim=0)  # [512]
                
                # Fuse image + captions
                combined = torch.cat([img_feat, caption_avg], dim=-1)  # [1024]
                fused_feat = self.caption_fusion(combined.unsqueeze(0)).squeeze(0)  # [512]
                
                enhanced_image_features.append(fused_feat)
            else:
                enhanced_image_features.append(img_feat)
        
        # Step 3: Stack and normalize
        enhanced_image_features = torch.stack(enhanced_image_features)
        enhanced_image_features = F.normalize(enhanced_image_features, dim=-1)
        
        # Step 4: Compute logits
        logits = (enhanced_image_features @ text_features.T) / self.clip.temperature
        
        # Return results
        metadata = {
            'logits_baseline': logits_baseline,
            'image_features_baseline': image_features.detach(),
            'text_features': text_features.detach(),
            'enhanced_image_features': enhanced_image_features.detach(),
            'retrieved_captions': retrieved_captions_list
        }
        
        return logits, metadata


if __name__ == "__main__":
    import yaml
    
    # Load config
    with open(str(Path(__file__).resolve().parents[1] / 'configs/default.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    
    device = config['TRAINING']['device']
    
    # Test model
    model = CaptionEnhancedCLIP(device=device).to(device)
    
    # Dummy data
    images = torch.randn(4, 3, 224, 224).to(device)
    texts = ["a dog", "a cat", "a bird", "a person"]
    
    # Forward pass
    logits, metadata = model(images, texts)
    
    print(f"Logits shape: {logits.shape}")
    print(f"✓ CaptionEnhancedCLIP test passed!")
