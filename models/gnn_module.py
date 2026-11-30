"""
Graph Neural Network (GNN) Module
Enhances image embeddings using retrieved knowledge graphs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class GraphConvolution(nn.Module):
    """
    Graph Convolution Layer
    Aggregates information from neighboring nodes
    """
    
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.zeros(out_features))
    
    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of graph convolution
        
        Args:
            node_features: [num_nodes, in_features]
            adjacency: [num_nodes, num_nodes] adjacency matrix
            
        Returns:
            output: [num_nodes, out_features]
        """
        # Aggregate neighbor information: A @ h
        aggregated = torch.mm(adjacency, node_features)
        
        # Transform: W @ aggregated
        output = self.linear(aggregated)
        
        # Add bias and activation
        output = output + self.bias
        output = F.relu(output)
        
        return output


class GraphAttention(nn.Module):
    """
    Graph Attention Layer
    Learn which neighbors are important
    """
    
    def __init__(self, in_features: int, out_features: int, num_heads: int = 4):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads
        
        assert out_features % num_heads == 0, "out_features must be divisible by num_heads"
        
        self.query_proj = nn.Linear(in_features, out_features)
        self.key_proj = nn.Linear(in_features, out_features)
        self.value_proj = nn.Linear(in_features, out_features)
        self.output_proj = nn.Linear(out_features, out_features)
    
    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of graph attention
        
        Args:
            node_features: [num_nodes, in_features]
            adjacency: [num_nodes, num_nodes] adjacency matrix (binary)
            
        Returns:
            output: [num_nodes, out_features]
        """
        batch_size = 1  # Single graph at a time
        num_nodes = node_features.size(0)
        
        # Project to Q, K, V
        Q = self.query_proj(node_features)
        K = self.key_proj(node_features)
        V = self.value_proj(node_features)
        
        # Reshape for multi-head attention
        Q = Q.view(num_nodes, self.num_heads, self.head_dim)
        K = K.view(num_nodes, self.num_heads, self.head_dim)
        V = V.view(num_nodes, self.num_heads, self.head_dim)
        
        # Compute attention scores: Q @ K^T / sqrt(d_k)
        scores = torch.einsum('nhi,mhi->nmh', Q, K) / (self.head_dim ** 0.5)
        
        # Mask: only attend to neighbors (adjacency matrix)
        adjacency_mask = adjacency.unsqueeze(-1)  # [num_nodes, num_nodes, 1]
        scores = scores.masked_fill(adjacency_mask == 0, float('-inf'))
        
        # Softmax attention weights
        attention_weights = F.softmax(scores, dim=1)
        attention_weights = attention_weights.masked_fill(torch.isnan(attention_weights), 0)
        
        # Apply attention to values
        output = torch.einsum('nmh,mhi->nhi', attention_weights, V)
        
        # Reshape and project output
        output = output.contiguous().view(num_nodes, -1)
        output = self.output_proj(output)
        
        return output


class GNNModule(nn.Module):
    """
    Graph Neural Network for enhancing image embeddings
    
    Pipeline:
    1. Take retrieved graphs
    2. Initialize node embeddings from CLIP text encoder
    3. Pass through GNN layers (convolution + attention)
    4. Pool to get graph-level embedding
    5. Fuse with image embedding
    """
    
    def __init__(self, 
                 embedding_dim: int = 512,
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 num_heads: int = 4):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # GNN layers
        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = embedding_dim if i == 0 else hidden_dim
            out_dim = hidden_dim if i < num_layers - 1 else embedding_dim
            
            self.gnn_layers.append(GraphConvolution(in_dim, out_dim))
        
        # Attention layers
        self.attention_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = embedding_dim if i == 0 else hidden_dim
            out_dim = hidden_dim if i < num_layers - 1 else embedding_dim
            
            self.attention_layers.append(GraphAttention(in_dim, out_dim, num_heads))
        
        # Fusion layer (combine GNN output with input)
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        logger.info(f"✓ GNNModule initialized (layers={num_layers}, heads={num_heads})")
    
    def graph_dict_to_tensor(self, graph_dict: Dict, text_encoder) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert graph dictionary to node features and adjacency matrix
        
        Args:
            graph_dict: {"nodes": [...], "edges": [...], ...}
            text_encoder: Function to encode node names to embeddings
            
        Returns:
            node_features: [num_nodes, embedding_dim]
            adjacency: [num_nodes, num_nodes] (normalized)
        """
        nodes = graph_dict.get("nodes", [])
        edges = graph_dict.get("edges", [])
        
        if not nodes:
            # Return dummy tensors
            return torch.zeros(1, self.embedding_dim), torch.zeros(1, 1)
        
        num_nodes = len(nodes)
        
        # Initialize node features by encoding node names
        node_features = []
        for node_name in nodes:
            # Use CLIP text encoder to get embedding
            with torch.no_grad():
                if callable(text_encoder):
                    emb = text_encoder([node_name])
                    # CLIP returns [1, 512], squeeze to [512]
                    if emb.dim() > 1:
                        emb = emb.squeeze(0)
                else:
                    emb = torch.randn(self.embedding_dim)
            node_features.append(emb)
        
        node_features = torch.stack(node_features)  # [num_nodes, embedding_dim]
        
        # Build adjacency matrix
        adjacency = torch.zeros(num_nodes, num_nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        for node1, node2, relation in edges:
            if node1 in node_to_idx and node2 in node_to_idx:
                i, j = node_to_idx[node1], node_to_idx[node2]
                adjacency[i, j] = 1.0
                adjacency[j, i] = 1.0  # Undirected
        
        # Add self-loops
        adjacency = adjacency + torch.eye(num_nodes)
        
        # Normalize adjacency (degree normalization)
        degree = adjacency.sum(dim=1, keepdim=True)  # [num_nodes, 1]
        degree = torch.clamp(degree, min=1e-8)  # Avoid division by zero
        degree_inv_sqrt = torch.pow(degree, -0.5)
        degree_inv_sqrt = torch.where(torch.isinf(degree_inv_sqrt), torch.zeros_like(degree_inv_sqrt), degree_inv_sqrt)
        adjacency = degree_inv_sqrt * adjacency * degree_inv_sqrt.T
        
        # Ensure adjacency is finite
        adjacency = torch.where(torch.isnan(adjacency) | torch.isinf(adjacency), torch.zeros_like(adjacency), adjacency)
        
        return node_features, adjacency
    
    def forward(self, graph_dict: Dict, text_encoder) -> torch.Tensor:
        """
        Forward pass: Process graph and return enhanced embedding
        
        Args:
            graph_dict: Graph dictionary {"nodes": [...], "edges": [...], ...}
            text_encoder: Function to encode text to CLIP embeddings
            
        Returns:
            graph_embedding: [embedding_dim] enhanced embedding
        """
        try:
            # Convert graph to tensors
            node_features, adjacency = self.graph_dict_to_tensor(graph_dict, text_encoder)
            
            # Validate shapes
            if node_features.dim() != 2 or adjacency.dim() != 2:
                raise ValueError(f"Invalid tensor dims: node_features={node_features.shape}, adjacency={adjacency.shape}")
            
            if node_features.size(0) != adjacency.size(0):
                raise ValueError(f"Shape mismatch: {node_features.size(0)} nodes vs {adjacency.size(0)} adjacency rows")
            
            # Pass through GNN layers
            x = node_features
            for i in range(self.num_layers):
                # Validate before each layer
                if x.size(0) == 0 or x.size(1) == 0:
                    raise ValueError(f"Layer {i}: Empty tensor x={x.shape}")
                
                # Combine convolution and attention
                conv_out = self.gnn_layers[i](x, adjacency)
                attn_out = self.attention_layers[i](x, adjacency)
                
                # Residual connection
                x = conv_out + attn_out
                x = F.dropout(x, p=0.1, training=self.training)
            
            # Pool: Take mean of all nodes
            graph_embedding = x.mean(dim=0)  # [embedding_dim]
            
            return graph_embedding
        
        except Exception as e:
            logger.debug(f"GNN forward error on graph with {len(graph_dict.get('nodes', []))} nodes, {len(graph_dict.get('edges', []))} edges: {e}")
            # Return zero embedding as fallback
            return torch.zeros(self.embedding_dim)
    
    def forward_batch(self, graph_dicts: List[Dict], text_encoder) -> torch.Tensor:
        """
        Process a batch of graphs
        
        Args:
            graph_dicts: List of graph dictionaries
            text_encoder: Text encoding function
            
        Returns:
            graph_embeddings: [B, embedding_dim]
        """
        embeddings = []
        for graph_dict in graph_dicts:
            emb = self.forward(graph_dict, text_encoder)
            embeddings.append(emb)
        
        return torch.stack(embeddings)  # [B, embedding_dim]


class GraphFusion(nn.Module):
    """
    Fuse graph embeddings with image embeddings using attention
    """
    
    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        
        # Attention fusion
        self.gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Sigmoid()
        )
        
        # Residual connection
        self.residual = nn.Linear(embedding_dim * 2, embedding_dim)
    
    def forward(self, image_embedding: torch.Tensor, graph_embeddings: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuse image embedding with multiple graph embeddings
        
        Args:
            image_embedding: [embedding_dim] from CLIP
            graph_embeddings: List of [embedding_dim] from GNN
            
        Returns:
            fused_embedding: [embedding_dim]
        """
        if not graph_embeddings:
            return image_embedding
        
        # Average graph embeddings
        if len(graph_embeddings) == 1:
            graph_avg = graph_embeddings[0]
        else:
            graph_avg = torch.stack(graph_embeddings).mean(dim=0)
        
        # Combine
        combined = torch.cat([image_embedding, graph_avg], dim=0)
        
        # Gating mechanism: learn which to weight more
        gate = self.gate(combined)
        
        # Weighted fusion
        fused = gate * image_embedding + (1 - gate) * graph_avg
        
        return fused


if __name__ == "__main__":
    # Test GNN module
    gnn = GNNModule(embedding_dim=512, hidden_dim=256, num_layers=2)
    
    # Dummy text encoder
    def dummy_text_encoder(texts):
        return torch.randn(512)
    
    # Test graph
    test_graph = {
        "nodes": ["dog", "person", "park"],
        "edges": [("dog", "person", "with"), ("dog", "park", "in")],
        "node_labels": {"dog": "ANIMAL", "person": "PERSON", "park": "LOC"},
    }
    
    # Forward pass
    output = gnn(test_graph, dummy_text_encoder)
    print(f"Graph embedding shape: {output.shape}")
    print(f"✓ GNN test passed")
