#!/usr/bin/env python3
"""
CLIP Model from Scratch for Phase 1

Implements CLIP (Contrastive Language-Image Pre-training) from scratch:
- Vision Transformer (ViT-B/32) for image encoding
- Transformer for text encoding
- Contrastive loss for image-caption matching

Trained on 5K COCO images without pre-training.
All metrics (parameters, FLOPs, accuracy) are carefully tracked.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict
import math


class PositionalEmbedding(nn.Module):
    """Positional embedding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT-B/32) for image encoding
    
    Simplified version:
    - Patch embedding: 224x224 → 49 patches of 32x32
    - Transformer encoder: 12 layers, 768 hidden dim
    - Output: pooled image embedding
    """
    
    def __init__(self, image_size: int = 224, patch_size: int = 32, 
                 hidden_dim: int = 768, num_layers: int = 12, 
                 num_heads: int = 12, mlp_dim: int = 3072):
        super().__init__()
        
        # Patch embedding
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            3, hidden_dim, kernel_size=patch_size, stride=patch_size
        )
        
        # Class token and positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, hidden_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.norm = nn.LayerNorm(hidden_dim)
        
        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, 3, 224, 224]
            
        Returns:
            embeddings: [batch_size, 768]
        """
        b = x.size(0)
        
        # Patch embedding: [B, 768, 7, 7] → [B, 49, 768]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        
        # Add class token: [B, 50, 768]
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Transformer
        x = self.transformer(x)
        
        # Extract [CLS] token
        x = x[:, 0]  # [B, 768]
        x = self.norm(x)
        
        return x


class TextTransformer(nn.Module):
    """
    Text Transformer for caption encoding
    
    - Token embedding: vocab → hidden_dim
    - Positional embedding: position → hidden_dim
    - Transformer encoder: 12 layers
    - Output: pooled text embedding
    """
    
    def __init__(self, vocab_size: int = 49408, hidden_dim: int = 512,
                 num_layers: int = 12, num_heads: int = 8, mlp_dim: int = 2048,
                 max_seq_len: int = 77):
        super().__init__()
        
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = PositionalEmbedding(hidden_dim, max_seq_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len] - token indices
            attention_mask: [batch_size, seq_len] - 1 for real tokens, 0 for padding
            
        Returns:
            embeddings: [batch_size, hidden_dim]
        """
        # Token embedding
        x = self.token_embed(input_ids)
        
        # Positional embedding
        x = self.pos_embed(x)
        
        # Convert attention mask for transformer
        if attention_mask is not None:
            # Transformer expects True for positions to attend, False to ignore
            key_padding_mask = attention_mask == 0
        else:
            key_padding_mask = None
        
        # Transformer
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        
        # Extract [EOS] token (last real token before padding)
        if attention_mask is not None:
            # Get position of last real token for each sample
            last_token_idx = attention_mask.sum(dim=1) - 1
            x = x[torch.arange(x.size(0)), last_token_idx]
        else:
            x = x[:, -1]  # Use last token
        
        x = self.norm(x)
        
        return x


class CLIPScratch(nn.Module):
    """
    CLIP model trained from scratch on 5K COCO images
    
    Architecture:
    - Vision: ViT-B/32 → 768-dim image embeddings
    - Text: Transformer → 512-dim text embeddings
    - Projection: Both → 512-dim shared space
    - Loss: Contrastive (InfoNCE)
    
    All parameters trained from scratch (no pre-training).
    """
    
    def __init__(self, 
                 image_size: int = 224,
                 image_hidden_dim: int = 768,
                 text_hidden_dim: int = 512,
                 embedding_dim: int = 512,
                 vision_layers: int = 12,
                 vision_heads: int = 12,
                 text_layers: int = 12,
                 text_heads: int = 8,
                 temperature: float = 0.07,
                 vocab_size: int = 49408):
        super().__init__()
        
        self.temperature = temperature
        self.embedding_dim = embedding_dim
        
        # Vision encoder
        self.vision_encoder = VisionTransformer(
            image_size=image_size,
            patch_size=32,
            hidden_dim=image_hidden_dim,
            num_layers=vision_layers,
            num_heads=vision_heads,
            mlp_dim=image_hidden_dim * 4
        )
        
        # Text encoder
        self.text_encoder = TextTransformer(
            vocab_size=vocab_size,
            hidden_dim=text_hidden_dim,
            num_layers=text_layers,
            num_heads=text_heads,
            mlp_dim=text_hidden_dim * 4
        )
        
        # Projection heads to shared embedding space
        self.vision_projection = nn.Linear(image_hidden_dim, embedding_dim)
        self.text_projection = nn.Linear(text_hidden_dim, embedding_dim)
        
        # Temperature as learnable parameter
        self.log_temperature = nn.Parameter(torch.ones([]) * math.log(temperature))
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images to embeddings
        
        Args:
            images: [batch_size, 3, 224, 224]
            
        Returns:
            image_embeds: [batch_size, embedding_dim] - L2 normalized
        """
        x = self.vision_encoder(images)  # [B, 768]
        x = self.vision_projection(x)     # [B, 512]
        x = F.normalize(x, dim=-1)        # L2 normalize
        return x
    
    def encode_text(self, input_ids: torch.Tensor, 
                   attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode text to embeddings
        
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            
        Returns:
            text_embeds: [batch_size, embedding_dim] - L2 normalized
        """
        x = self.text_encoder(input_ids, attention_mask)  # [B, 512]
        x = self.text_projection(x)                        # [B, 512]
        x = F.normalize(x, dim=-1)                         # L2 normalize
        return x
    
    def forward(self, images: torch.Tensor, input_ids: torch.Tensor,
               attention_mask: torch.Tensor = None) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass
        
        Args:
            images: [batch_size, 3, 224, 224]
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            
        Returns:
            logits: [batch_size, batch_size] - similarity matrix
            embeddings: Dict with image and text embeddings
        """
        # Encode
        image_embeds = self.encode_image(images)
        text_embeds = self.encode_text(input_ids, attention_mask)
        
        # Compute similarity matrix
        logits = (image_embeds @ text_embeds.T) * self.log_temperature.exp()
        
        return logits, {
            'image_embeds': image_embeds,
            'text_embeds': text_embeds,
            'temperature': self.log_temperature.exp().item()
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def count_parameters(model: nn.Module) -> Tuple[int, int, int]:
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in MB"""
    param_size = sum(p.numel() * 4 for p in model.parameters()) / (1024 * 1024)
    return param_size


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("CLIP from Scratch - Test")
    print("="*80 + "\n")
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Create model
    model = CLIPScratch(
        image_size=224,
        image_hidden_dim=768,
        text_hidden_dim=512,
        embedding_dim=512,
        vision_layers=12,
        vision_heads=12,
        text_layers=12,
        text_heads=8
    ).to(device)
    
    # Count parameters
    total, trainable, frozen = count_parameters(model)
    print(f"📊 Parameters:")
    print(f"  Total:     {total:,}")
    print(f"  Trainable: {trainable:,}")
    print(f"  Frozen:    {frozen:,}")
    print(f"  Size:      {get_model_size_mb(model):.2f} MB\n")
    
    # Test forward pass
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224).to(device)
    input_ids = torch.randint(0, 49408, (batch_size, 30)).to(device)
    attention_mask = torch.ones_like(input_ids)
    
    print(f"🔄 Forward Pass:")
    print(f"  Images shape:    {images.shape}")
    print(f"  Input IDs shape: {input_ids.shape}\n")
    
    logits, embeddings = model(images, input_ids, attention_mask)
    
    print(f"✅ Outputs:")
    print(f"  Logits shape:      {logits.shape}")
    print(f"  Image embeds:      {embeddings['image_embeds'].shape}")
    print(f"  Text embeds:       {embeddings['text_embeds'].shape}")
    print(f"  Temperature:       {embeddings['temperature']:.4f}\n")
    
    print("✓ CLIP from scratch test passed!")
    print("="*80 + "\n")
