"""
CLIP Baseline Model for Image-Text Classification
This is our starting point for Graph RAG enhancement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor
import logging

logger = logging.getLogger(__name__)


class CLIPBaseline(nn.Module):
    """
    Pre-trained CLIP model for image classification
    - Vision Transformer (ViT-B/32) for image encoding
    - Transformer for text encoding
    - Fine-tune only projection heads for efficiency
    """
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", freeze_encoders=True, device="cpu"):
        super().__init__()
        self.device = device
        self.model_name = model_name
        
        # Load pre-trained CLIP
        logger.info(f"Loading {model_name}...")
        self.clip = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Freeze encoders if specified (default: True)
        if freeze_encoders:
            logger.info("Freezing vision and text encoders")
            for param in self.clip.vision_model.parameters():
                param.requires_grad = False
            for param in self.clip.text_model.parameters():
                param.requires_grad = False
            
            # Unfreeze only projection heads
            for param in self.clip.visual_projection.parameters():
                param.requires_grad = True
            for param in self.clip.text_projection.parameters():
                param.requires_grad = True
        else:
            logger.info("All parameters will be fine-tuned")
        
        # Temperature parameter for contrastive learning (learnable)
        self.temperature = nn.Parameter(torch.ones([]) * 0.07)
        
        logger.info(f"✓ CLIP Baseline initialized on {device}")
        self._print_trainable_params()
    
    def _print_trainable_params(self):
        """Print trainable parameter count"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    def encode_image(self, images):
        """
        Encode images using CLIP vision encoder
        
        Args:
            images: Tensor [B, 3, 224, 224] or PIL images
            
        Returns:
            image_features: Tensor [B, 512] normalized embeddings
        """
        with torch.no_grad():
            image_output = self.clip.get_image_features(images)
        
        # Extract tensor from BaseModelOutputWithPooling
        if hasattr(image_output, 'pooler_output'):
            image_features = image_output.pooler_output
        elif isinstance(image_output, torch.Tensor):
            image_features = image_output
        else:
            # Fallback: try to get the last_hidden_state
            image_features = image_output.last_hidden_state.mean(dim=1)
        
        # L2 normalization
        image_features = F.normalize(image_features, dim=-1)
        return image_features
    
    def encode_text(self, texts):
        """
        Encode texts using CLIP text encoder
        
        Args:
            texts: List of text strings
            
        Returns:
            text_features: Tensor [B, 512] normalized embeddings
        """
        # Tokenize
        if isinstance(texts, list):
            inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        else:
            inputs = texts
        
        with torch.no_grad():
            text_output = self.clip.get_text_features(**inputs)
        
        # Extract tensor from BaseModelOutputWithPooling
        if hasattr(text_output, 'pooler_output'):
            text_features = text_output.pooler_output
        elif isinstance(text_output, torch.Tensor):
            text_features = text_output
        else:
            # Fallback: try to get the last_hidden_state
            text_features = text_output.last_hidden_state.mean(dim=1)
        
        # L2 normalization
        text_features = F.normalize(text_features, dim=-1)
        return text_features
    
    def forward(self, images, texts):
        """
        Forward pass: compute image-text matching scores
        
        Args:
            images: Tensor [B, 3, 224, 224] or PIL images
            texts: List of text strings or tokenized tensors
            
        Returns:
            logits: Tensor [B, B] similarity matrix
            image_features: Tensor [B, 512]
            text_features: Tensor [B, 512]
        """
        # Encode
        image_features = self.encode_image(images)
        text_features = self.encode_text(texts)
        
        # Compute similarity with temperature scaling
        logits_per_image = (image_features @ text_features.T) / self.temperature
        
        return logits_per_image, image_features, text_features
    
    def contrastive_loss(self, image_features, text_features):
        """
        Compute contrastive loss (InfoNCE)
        
        Args:
            image_features: [B, 512]
            text_features: [B, 512]
            
        Returns:
            loss: scalar
        """
        batch_size = image_features.size(0)
        
        # Similarity matrix: [B, B]
        logits = (image_features @ text_features.T) / self.temperature
        
        # Targets: [0, 1, 2, ..., B-1]
        targets = torch.arange(batch_size, device=self.device)
        
        # Bidirectional contrastive loss
        loss_img_txt = F.cross_entropy(logits, targets)
        loss_txt_img = F.cross_entropy(logits.T, targets)
        
        return (loss_img_txt + loss_txt_img) / 2
    
    def get_matching_score(self, images, texts):
        """
        Get matching probability for each image-text pair
        
        Args:
            images: [B, 3, 224, 224]
            texts: List of B text strings
            
        Returns:
            scores: [B] matching probabilities (0-1)
        """
        batch_size = len(texts) if isinstance(texts, list) else texts.size(0)
        
        image_features = self.encode_image(images)
        text_features = self.encode_text(texts)
        
        # Diagonal similarity (matching pairs)
        scores = (image_features * text_features).sum(dim=1)  # Cosine similarity
        scores = (scores + 1) / 2  # Normalize to [0, 1]
        
        return scores
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state': self.state_dict(),
            'temperature': self.temperature.item(),
        }, path)
        logger.info(f"✓ Checkpoint saved to {path}")
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state'])
        logger.info(f"✓ Checkpoint loaded from {path}")
