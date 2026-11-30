"""
Complete Graph RAG Model
Integrates CLIP baseline + Text-to-Graph + Graph Retrieval + GNN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import logging

from .clip_baseline import CLIPBaseline
from .gnn_module import GNNModule, GraphFusion
from utils.text_to_graph import TextToGraphConverter
from utils.graph_retrieval import GraphRetrieval

logger = logging.getLogger(__name__)


class GraphRAG(nn.Module):
    """
    Graph Retrieval-Augmented Generation for Vision-Language Models
    
    Architecture:
    1. CLIP: Encode image + text
    2. Text→Graph: Extract knowledge graph from captions
    3. Graph Retrieval: Find relevant subgraphs from knowledge base
    4. GNN: Enhance image embedding using graph context
    5. Fusion: Combine image + graph embeddings
    6. Matching Head: Classify or rank
    """
    
    def __init__(self,
                 clip_model="openai/clip-vit-base-patch32",
                 embedding_dim=512,
                 gnn_hidden_dim=256,
                 gnn_layers=2,
                 num_heads=4,
                 use_graph_retrieval=True,
                 num_retrieved_graphs=3,
                 device="cpu"):
        super().__init__()
        
        self.device = device
        self.embedding_dim = embedding_dim
        self.use_graph_retrieval = use_graph_retrieval
        self.num_retrieved_graphs = num_retrieved_graphs
        
        # Component 1: CLIP Baseline
        logger.info("Initializing CLIP baseline...")
        self.clip = CLIPBaseline(clip_model, freeze_encoders=True, device=device)
        
        # Component 2: Text-to-Graph Converter
        logger.info("Initializing Text-to-Graph converter...")
        self.text_to_graph = TextToGraphConverter()
        
        # Component 3: Graph Retrieval
        logger.info("Initializing Graph Retrieval...")
        # Pass CLIP encoder for semantic graph embeddings
        self.graph_retrieval = GraphRetrieval(embedding_dim=embedding_dim, clip_encoder=self.clip)
        
        # Load pre-built knowledge base if available
        import os
        import pickle
        kb_path = os.path.join(
           os.path.dirname(os.path.dirname(__file__)),
           'data', 'knowledge_base.pkl'
        )
        if os.path.exists(kb_path):
           try:
               logger.info(f"Loading knowledge base from {kb_path}...")
               with open(kb_path, 'rb') as f:
                   kb_data = pickle.load(f)
               self.graph_retrieval.graph_db = kb_data['graph_db']
               self.graph_retrieval.embeddings = kb_data['embeddings']
               self.graph_retrieval._build_index()
               embedding_type = kb_data.get('embedding_type', 'unknown')
               logger.info(f"✓ Loaded knowledge base with {len(self.graph_retrieval.graph_db)} graphs ({embedding_type})")
           except Exception as e:
               logger.warning(f"Failed to load knowledge base: {e}")
        else:
           logger.info(f"Knowledge base not found at {kb_path}")
        
        # Component 4: GNN Module
        logger.info("Initializing GNN module...")
        self.gnn = GNNModule(
            embedding_dim=embedding_dim,
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_layers,
            num_heads=num_heads
        ).to(device)
        
        # Component 5: Graph Fusion
        logger.info("Initializing Graph Fusion...")
        self.fusion = GraphFusion(embedding_dim=embedding_dim).to(device)
        
        logger.info("✓ GraphRAG model initialized")
    
    def build_graph_knowledge_base(self, captions: List[str]):
        """
        Build knowledge base from captions
        
        Args:
            captions: List of image captions
        """
        logger.info(f"Building knowledge base from {len(captions)} captions...")
        
        graph_dicts = []
        for caption in captions:
            try:
                graph_dict = self.text_to_graph.text_to_graph_dict(caption)
                if graph_dict["num_nodes"] > 0:  # Only add non-empty graphs
                    graph_dicts.append(graph_dict)
            except Exception as e:
                logger.warning(f"Failed to convert caption: {caption}, error: {e}")
        
        if not graph_dicts:
            logger.warning("No valid graphs created from captions")
            return
        
        self.graph_retrieval.add_graphs(graph_dicts)
        
        stats = self.graph_retrieval.get_statistics()
        logger.info(f"✓ Knowledge base built: {stats['num_graphs']} graphs")
        logger.info(f"  Average nodes: {stats.get('avg_nodes', 0):.1f}")
        logger.info(f"  Average edges: {stats.get('avg_edges', 0):.1f}")
    
    def forward(self, 
                images: torch.Tensor,
                texts: List[str],
                use_graph=True) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass through Graph RAG
        
        Args:
            images: [B, 3, 224, 224]
            texts: List of B text strings
            use_graph: Whether to use graph retrieval
            
        Returns:
            logits: [B, B] similarity matrix
            metadata: Dictionary with intermediate results
        """
        batch_size = images.size(0)
        metadata = {}
        
        # Step 1: CLIP encoding
        logits_baseline, image_features, text_features = self.clip(images, texts)
        metadata["logits_baseline"] = logits_baseline
        metadata["image_features_baseline"] = image_features.detach()
        metadata["text_features"] = text_features.detach()
        
        # Step 2-5: Graph RAG enhancement (if enabled)
        if use_graph and self.use_graph_retrieval:
            enhanced_image_features = []
            retrieved_graphs_list = []
            
            for b in range(batch_size):
                # Get single image feature
                img_feat = image_features[b]  # [embedding_dim]
                
                # Retrieve relevant graphs
                retrieved_graphs = self.graph_retrieval.retrieve(
                    img_feat.cpu().detach().numpy(),
                    k=self.num_retrieved_graphs
                )
                retrieved_graphs_list.append(retrieved_graphs)
                
                # Process graphs with GNN
                graph_embeddings = []
                for graph_dict, similarity in retrieved_graphs:
                    try:
                        graph_emb = self.gnn(graph_dict, self.clip.encode_text)
                        graph_embeddings.append(graph_emb.to(self.device))
                    except Exception as e:
                        logger.warning(f"Failed to process graph: {e}")
                
                # Fuse with image feature
                if graph_embeddings:
                    enhanced_feat = self.fusion(img_feat, graph_embeddings)
                else:
                    enhanced_feat = img_feat
                
                enhanced_image_features.append(enhanced_feat)
            
            # Stack enhanced features
            enhanced_image_features = torch.stack(enhanced_image_features)
            
            # Normalize
            enhanced_image_features = F.normalize(enhanced_image_features, dim=-1)
            
            # Recompute logits with enhanced features
            logits = (enhanced_image_features @ text_features.T) / self.clip.temperature
            
            metadata["enhanced_image_features"] = enhanced_image_features.detach()
            metadata["retrieved_graphs"] = retrieved_graphs_list
        else:
            logits = logits_baseline
        
        return logits, metadata
    
    def compute_loss(self, logits: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute contrastive loss
        
        Args:
            logits: [B, B] similarity matrix
            labels: [B] ground truth labels (optional)
            
        Returns:
            loss: scalar
        """
        batch_size = logits.size(0)
        
        # Targets: diagonal (matching pairs)
        targets = torch.arange(batch_size, device=self.device)
        
        # Contrastive loss (bidirectional)
        loss_img_txt = F.cross_entropy(logits, targets)
        loss_txt_img = F.cross_entropy(logits.T, targets)
        
        return (loss_img_txt + loss_txt_img) / 2
    
    def classify(self, 
                 images: torch.Tensor,
                 class_names: List[str],
                 use_graph=True) -> torch.Tensor:
        """
        Classify images using available class names
        
        Args:
            images: [B, 3, 224, 224]
            class_names: List of N class names
            use_graph: Whether to use graph
            
        Returns:
            probs: [B, N] classification probabilities
        """
        # Create captions for each class
        captions = [f"a photo of a {name}" for name in class_names]
        
        # Forward pass
        logits, _ = self.forward(images, captions, use_graph=use_graph)
        
        # Get probabilities
        probs = torch.softmax(logits, dim=1)
        
        return probs
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'clip_state': self.clip.state_dict(),
            'gnn_state': self.gnn.state_dict(),
            'fusion_state': self.fusion.state_dict(),
            'model_name': self.__class__.__name__,
        }
        torch.save(checkpoint, path)
        logger.info(f"✓ Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.clip.load_state_dict(checkpoint['clip_state'])
        self.gnn.load_state_dict(checkpoint['gnn_state'])
        self.fusion.load_state_dict(checkpoint['fusion_state'])
        logger.info(f"✓ Checkpoint loaded from {path}")


# Utility functions
def create_graph_rag(use_graph=True, device="cpu"):
    """Factory function to create Graph RAG model"""
    return GraphRAG(
        clip_model="openai/clip-vit-base-patch32",
        embedding_dim=512,
        gnn_hidden_dim=256,
        gnn_layers=2,
        num_heads=4,
        use_graph_retrieval=use_graph,
        num_retrieved_graphs=3,
        device=device
    )
