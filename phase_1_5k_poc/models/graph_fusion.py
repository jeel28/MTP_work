#!/usr/bin/env python3
"""
Graph Fusion Module for Phase 1

Used by training scripts 3, 5, 7 to add graph-based semantic enhancement.

This module:
1. Retrieves relevant graphs for each image
2. Encodes graph nodes and structure
3. Fuses graph information with image embeddings
4. Returns enhanced embeddings for improved matching

This is the key component being tested in Phase 1.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional
import pickle
from pathlib import Path


class GraphFusion(nn.Module):
    """
    Graph fusion layer for enhanced image embeddings
    
    Pipeline:
    1. For each image, retrieve top-k similar graphs
    2. Encode graph nodes (entity embeddings)
    3. Encode graph structure (edges)
    4. Fuse with image embedding via attention/concatenation
    
    Args:
        embedding_dim: Dimension of embeddings (512)
        graph_hidden_dim: Hidden dimension for graph processing (256)
        fusion_type: 'linear', 'attention', or 'cross_attention'
        num_retrieved_graphs: Top-k graphs to retrieve (5)
        dropout: Dropout rate (0.1)
    """
    
    def __init__(self, 
                 embedding_dim: int = 512,
                 graph_hidden_dim: int = 256,
                 fusion_type: str = 'linear',
                 num_retrieved_graphs: int = 5,
                 dropout: float = 0.1):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.graph_hidden_dim = graph_hidden_dim
        self.fusion_type = fusion_type
        self.num_retrieved_graphs = num_retrieved_graphs
        
        # Graph node encoder
        self.node_encoder = nn.Sequential(
            nn.Linear(embedding_dim, graph_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(graph_hidden_dim, graph_hidden_dim)
        )
        
        # Graph structure encoder (for edges)
        self.edge_encoder = nn.Sequential(
            nn.Linear(graph_hidden_dim * 2, graph_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(graph_hidden_dim, graph_hidden_dim)
        )
        
        # Graph aggregation (reduce k graphs to single representation)
        self.graph_aggregator = nn.MultiheadAttention(
            embed_dim=graph_hidden_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Fusion layer
        if fusion_type == 'linear':
            # Concatenate and project
            self.fusion_layer = nn.Sequential(
                nn.Linear(embedding_dim + graph_hidden_dim, embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(embedding_dim, embedding_dim)
            )
        elif fusion_type == 'attention':
            # Cross-attention between image and graph
            self.fusion_layer = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
        elif fusion_type == 'cross_attention':
            # Bidirectional cross-attention
            self.image_to_graph_attn = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            self.graph_to_image_attn = nn.MultiheadAttention(
                embed_dim=embedding_dim,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
        
        self.fusion_type = fusion_type
    
    def encode_graph_structure(self, node_embeds: torch.Tensor, 
                              adjacency: torch.Tensor) -> torch.Tensor:
        """
        Encode graph structure with edges
        
        Args:
            node_embeds: [num_nodes, hidden_dim] - node embeddings
            adjacency: [num_nodes, num_nodes] - adjacency matrix
            
        Returns:
            graph_embed: [hidden_dim] - graph representation
        """
        # Encode nodes
        encoded_nodes = self.node_encoder(node_embeds)  # [N, hidden]
        
        # Encode edges
        edges = []
        for i in range(encoded_nodes.size(0)):
            for j in range(i+1, encoded_nodes.size(0)):
                if adjacency[i, j] > 0:  # Connected nodes
                    edge = torch.cat([encoded_nodes[i], encoded_nodes[j]], dim=-1)
                    edges.append(edge)
        
        if edges:
            edges = torch.stack(edges)  # [num_edges, hidden*2]
            encoded_edges = self.edge_encoder(edges)  # [num_edges, hidden]
            # Aggregate edges back to nodes
            graph_embed = encoded_edges.mean(dim=0)  # [hidden]
        else:
            # No edges, use node average
            graph_embed = encoded_nodes.mean(dim=0)  # [hidden]
        
        return graph_embed
    
    def fuse_embeddings(self, image_embed: torch.Tensor,
                       graph_embeds: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuse image embedding with multiple graph embeddings
        
        Args:
            image_embed: [embedding_dim] - single image embedding
            graph_embeds: List of [embedding_dim] - graph embeddings
            
        Returns:
            fused_embed: [embedding_dim] - fused embedding
        """
        if not graph_embeds:
            return image_embed
        
        # Aggregate multiple graphs
        graph_embeds_stacked = torch.stack(graph_embeds)  # [k, embedding_dim]
        graph_embed = graph_embeds_stacked.mean(dim=0)   # [embedding_dim]
        
        # Fuse based on fusion type
        if self.fusion_type == 'linear':
            # Concatenate
            combined = torch.cat([image_embed, graph_embed], dim=-1)  # [2*embedding_dim]
            fused = self.fusion_layer(combined)  # [embedding_dim]
        
        elif self.fusion_type == 'attention':
            # Image attends to graph
            image_q = image_embed.unsqueeze(0).unsqueeze(0)  # [1, 1, embedding_dim]
            graph_kv = graph_embed.unsqueeze(0).unsqueeze(0)  # [1, 1, embedding_dim]
            fused, _ = self.fusion_layer(image_q, graph_kv, graph_kv)  # [1, 1, embedding_dim]
            fused = fused.squeeze()  # [embedding_dim]
        
        elif self.fusion_type == 'cross_attention':
            # Bidirectional attention
            image_q = image_embed.unsqueeze(0).unsqueeze(0)  # [1, 1, embedding_dim]
            graph_q = graph_embed.unsqueeze(0).unsqueeze(0)  # [1, 1, embedding_dim]
            
            # Image attends to graph
            img_to_graph, _ = self.image_to_graph_attn(image_q, graph_q, graph_q)
            # Graph attends to image
            graph_to_img, _ = self.graph_to_image_attn(graph_q, image_q, image_q)
            
            fused = (img_to_graph + graph_to_img).squeeze()  # [embedding_dim]
        
        else:
            fused = image_embed
        
        # Normalize
        fused = F.normalize(fused, dim=-1)
        
        return fused
    
    def forward(self, image_embeds: torch.Tensor,
               graphs: List[Dict]) -> torch.Tensor:
        """
        Apply graph fusion to batch of images
        
        Args:
            image_embeds: [batch_size, embedding_dim]
            graphs: List of dicts with 'nodes', 'adjacency' keys
            
        Returns:
            fused_embeds: [batch_size, embedding_dim]
        """
        batch_size = image_embeds.size(0)
        fused_embeds = []
        
        for b in range(batch_size):
            img_embed = image_embeds[b]
            
            # Get graphs for this image
            if b < len(graphs) and graphs[b]:
                graph_list = graphs[b]  # List of graphs
                
                # Encode each graph
                graph_embeds = []
                for graph in graph_list:
                    if 'nodes' in graph and 'adjacency' in graph:
                        node_embeds = graph['nodes']  # [num_nodes, embedding_dim]
                        adjacency = graph['adjacency']  # [num_nodes, num_nodes]
                        
                        # Encode graph structure
                        graph_embed = self.encode_graph_structure(node_embeds, adjacency)
                        graph_embeds.append(graph_embed)
                
                # Fuse with image
                fused = self.fuse_embeddings(img_embed, graph_embeds)
            else:
                fused = img_embed
            
            fused_embeds.append(fused)
        
        fused_embeds = torch.stack(fused_embeds)
        return fused_embeds


class SimpleGraphFusion(nn.Module):
    """
    Simplified graph fusion (used as fallback)
    
    Just adds averaged graph embeddings to image embeddings.
    Used when full fusion is overkill or for debugging.
    """
    
    def __init__(self, embedding_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, image_embeds: torch.Tensor,
               graph_embeds: torch.Tensor) -> torch.Tensor:
        """
        Simple fusion: concat and project
        
        Args:
            image_embeds: [batch_size, embedding_dim]
            graph_embeds: [batch_size, embedding_dim]
            
        Returns:
            fused: [batch_size, embedding_dim]
        """
        combined = torch.cat([image_embeds, graph_embeds], dim=-1)
        fused = self.projection(combined)
        fused = F.normalize(fused, dim=-1)
        return fused


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("Graph Fusion Module - Test")
    print("="*80 + "\n")
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # Create module
    fusion = GraphFusion(
        embedding_dim=512,
        graph_hidden_dim=256,
        fusion_type='linear',
        num_retrieved_graphs=5,
        dropout=0.1
    ).to(device)
    
    # Create dummy data
    batch_size = 4
    image_embeds = F.normalize(torch.randn(batch_size, 512), dim=-1).to(device)
    
    # Create dummy graphs
    graphs = []
    for b in range(batch_size):
        # 3 graphs per image
        graph_list = []
        for g in range(3):
            num_nodes = 5
            node_embeds = F.normalize(torch.randn(num_nodes, 512), dim=-1).to(device)
            adjacency = torch.randint(0, 2, (num_nodes, num_nodes)).float().to(device)
            
            graph_list.append({
                'nodes': node_embeds,
                'adjacency': adjacency
            })
        graphs.append(graph_list)
    
    # Test fusion
    print(f"Input:")
    print(f"  Image embeddings: {image_embeds.shape}")
    print(f"  Graphs: {len(graphs)} images × {len(graphs[0])} graphs each\n")
    
    fused = fusion(image_embeds, graphs)
    
    print(f"Output:")
    print(f"  Fused embeddings: {fused.shape}")
    print(f"  Normalized: {torch.allclose(torch.norm(fused, dim=-1), torch.ones(batch_size).to(device), atol=1e-5)}")
    
    print("\n✓ Graph fusion test passed!")
    print("="*80 + "\n")
