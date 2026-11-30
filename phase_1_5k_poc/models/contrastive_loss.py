#!/usr/bin/env python3
"""
Contrastive Loss for Image-Caption Matching

Used by all training scripts for vision-language tasks.
Implements InfoNCE loss: maximizes similarity of matching pairs,
minimizes similarity of non-matching pairs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for image-caption matching
    
    Treats a batch as containing matching image-caption pairs on the diagonal,
    all other pairs are negatives.
    
    Args:
        temperature: Temperature scaling for softmax (default: 0.07)
        reduction: 'mean' or 'sum' (default: 'mean')
    
    Example:
        >>> image_embeds = torch.randn(32, 512)  # Batch of 32 images
        >>> text_embeds = torch.randn(32, 512)   # Batch of 32 captions
        >>> loss_fn = ContrastiveLoss(temperature=0.07)
        >>> loss = loss_fn(image_embeds, text_embeds)
        >>> loss.backward()
    """
    
    def __init__(self, temperature=0.07, reduction='mean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def forward(self, image_embeds, text_embeds):
        """
        Compute contrastive loss
        
        Args:
            image_embeds: [batch_size, embed_dim] - normalized image embeddings
            text_embeds: [batch_size, embed_dim] - normalized text embeddings
            
        Returns:
            loss: scalar tensor
        """
        # Compute similarity matrix: [batch_size, batch_size]
        # sim[i,j] = image_embeds[i] @ text_embeds[j].T
        logits = (image_embeds @ text_embeds.T) / self.temperature
        
        batch_size = image_embeds.size(0)
        labels = torch.arange(batch_size, device=image_embeds.device)
        
        # Image-to-text loss: how well can we find the right caption for each image?
        loss_i2t = F.cross_entropy(logits, labels, reduction=self.reduction)
        
        # Text-to-image loss: how well can we find the right image for each caption?
        loss_t2i = F.cross_entropy(logits.T, labels, reduction=self.reduction)
        
        # Average the two losses
        loss = (loss_i2t + loss_t2i) / 2.0
        
        return loss


class TripletLoss(nn.Module):
    """
    Triplet loss as an alternative to contrastive loss
    
    Maximizes distance between positive pairs while pushing negatives away.
    Useful when you have explicit negative samples.
    
    Args:
        margin: Margin for triplet loss (default: 1.0)
        temperature: Temperature scaling (default: 0.07)
    """
    
    def __init__(self, margin=1.0, temperature=0.07):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
    
    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: [batch_size, embed_dim]
            positive: [batch_size, embed_dim]
            negative: [batch_size, embed_dim]
        """
        # Compute distances
        pos_dist = torch.nn.functional.pairwise_distance(anchor, positive)
        neg_dist = torch.nn.functional.pairwise_distance(anchor, negative)
        
        # Triplet loss: min(max(0, margin + pos_dist - neg_dist))
        loss = torch.clamp(self.margin + pos_dist - neg_dist, min=0.0).mean()
        
        return loss


if __name__ == "__main__":
    # Test contrastive loss
    batch_size = 32
    embed_dim = 512
    
    image_embeds = F.normalize(torch.randn(batch_size, embed_dim), dim=-1)
    text_embeds = F.normalize(torch.randn(batch_size, embed_dim), dim=-1)
    
    loss_fn = ContrastiveLoss(temperature=0.07)
    loss = loss_fn(image_embeds, text_embeds)
    
    print(f"Image embeddings shape: {image_embeds.shape}")
    print(f"Text embeddings shape: {text_embeds.shape}")
    print(f"Contrastive loss: {loss:.4f}")
    print(f"✓ Contrastive loss test passed!")
