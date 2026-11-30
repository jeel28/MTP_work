"""
Graph Retrieval Module
Retrieves relevant knowledge graphs for images using embedding similarity
"""

import numpy as np
import torch
import faiss
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class GraphRetrieval:
    """
    Retrieve relevant knowledge graphs for images
    
    Pipeline:
    1. Build knowledge base: Store graph embeddings + metadata
    2. Index graphs: Use FAISS for fast similarity search
    3. Retrieve: Find top-k similar graphs for query image embedding
    """
    
    def __init__(self, embedding_dim=512, use_gpu=False, clip_encoder=None):
        """
        Initialize graph retrieval system
        
        Args:
            embedding_dim: Dimension of image/graph embeddings (default: CLIP is 512)
            use_gpu: Whether to use GPU for FAISS
            clip_encoder: CLIP text encoder for semantic graph embeddings
        """
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu
        self.clip_encoder = clip_encoder  # CLIP encoder for semantic embeddings
        self.index = None
        self.graph_db = []  # Store original graphs
        self.embeddings = []  # Store graph embeddings
        
        logger.info(f"✓ GraphRetrieval initialized (embedding_dim={embedding_dim}, use_gpu={use_gpu}, clip_encoder={'enabled' if clip_encoder else 'disabled'})")
    
    def graph_to_embedding(self, graph_dict: Dict) -> np.ndarray:
        """
        Convert graph structure to semantic embedding using CLIP encoder
        
        Uses CLIP's text encoder to create semantic embeddings for graph nodes
        
        Args:
            graph_dict: Graph representation {nodes, edges, ...}
            
        Returns:
            embedding: [embedding_dim] vector representing the graph semantically
        """
        nodes = graph_dict.get("nodes", [])
        
        if not nodes:
            # Return zero vector for empty graphs
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        # Combine all node names into a single text
        # e.g., ["dog", "park", "tree"] → "dog park tree"
        graph_text = " ".join(nodes)
        
        if self.clip_encoder is None:
            # Fallback to simple heuristic if CLIP encoder not available
            logger.warning("CLIP encoder not available, using fallback embedding")
            embedding = np.zeros(self.embedding_dim)
            embedding[0] = min(len(nodes) / 20.0, 1.0)
            embedding[1] = min(len(graph_dict.get("edges", [])) / 30.0, 1.0)
            # Normalize
            norm = np.linalg.norm(embedding) + 1e-8
            return (embedding / norm).astype(np.float32)
        
        # Use CLIP text encoder to get semantic embedding
        try:
            with torch.no_grad():
                # Encode graph text using CLIP
                text_embedding = self.clip_encoder.encode_text([graph_text])  # [1, 512]
                embedding = text_embedding[0].cpu().numpy()  # [512]
                
                # Ensure it's normalized
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                
                return embedding.astype(np.float32)
        except Exception as e:
            logger.warning(f"Failed to encode graph text with CLIP: {e}, using fallback")
            # Fallback to simple embedding
            embedding = np.zeros(self.embedding_dim)
            embedding[0] = min(len(nodes) / 20.0, 1.0)
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            return embedding.astype(np.float32)
    
    def add_graphs(self, graph_dicts: List[Dict]):
        """
        Add graphs to knowledge base
        
        Args:
            graph_dicts: List of graph dictionaries
        """
        logger.info(f"Adding {len(graph_dicts)} graphs to knowledge base...")
        
        for i, graph_dict in enumerate(graph_dicts):
            # Convert to embedding
            embedding = self.graph_to_embedding(graph_dict)
            
            # Store
            self.graph_db.append(graph_dict)
            self.embeddings.append(embedding)
        
        # Build FAISS index
        self._build_index()
        
        logger.info(f"✓ Knowledge base built: {len(self.graph_db)} graphs indexed")
    
    def _build_index(self):
        """Build FAISS index from embeddings"""
        if not self.embeddings:
            logger.warning("No graphs to index")
            return
        
        embeddings_array = np.array(self.embeddings)
        
        # Create index
        logger.info("Building FAISS index...")
        self.index = faiss.IndexFlatL2(self.embedding_dim)  # L2 distance
        
        if self.use_gpu:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            except:
                logger.warning("GPU index failed, falling back to CPU")
        
        # Add embeddings
        self.index.add(embeddings_array)
        
        logger.info(f"✓ FAISS index built with {self.index.ntotal} vectors")
    
    def retrieve(self, image_embedding: np.ndarray, k: int = 3) -> List[Tuple[Dict, float]]:
        """
        Retrieve top-k graphs similar to image embedding
        
        Args:
            image_embedding: [embedding_dim] image embedding from CLIP
            k: Number of graphs to retrieve
            
        Returns:
            results: List of (graph_dict, similarity_score)
        """
        if self.index is None or len(self.graph_db) == 0:
            logger.warning("Knowledge base is empty")
            return []
        
        # Ensure embedding is float32 and properly shaped
        image_embedding = np.array(image_embedding, dtype=np.float32).reshape(1, -1)
        
        # Search
        distances, indices = self.index.search(image_embedding, min(k, len(self.graph_db)))
        
        # Convert distances to similarities (lower distance = higher similarity)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.graph_db):
                # Convert L2 distance to similarity score [0, 1]
                similarity = 1.0 / (1.0 + dist)
                results.append((self.graph_db[int(idx)], similarity))
        
        return results
    
    def retrieve_batch(self, image_embeddings: np.ndarray, k: int = 3) -> List[List[Tuple[Dict, float]]]:
        """
        Retrieve graphs for a batch of images
        
        Args:
            image_embeddings: [B, embedding_dim] batch of embeddings
            k: Number of graphs per image
            
        Returns:
            results: List of B items, each containing k (graph, score) tuples
        """
        results = []
        for emb in image_embeddings:
            results.append(self.retrieve(emb, k))
        return results
    
    def graph_to_text(self, graph_dict: Dict) -> str:
        """
        Convert graph back to textual description
        
        Args:
            graph_dict: Graph dictionary
            
        Returns:
            text: Natural language description
        """
        nodes = graph_dict.get("nodes", [])
        edges = graph_dict.get("edges", [])
        
        # Simple description
        text = f"Objects: {', '.join(nodes)}. "
        
        for node1, node2, relation in edges:
            text += f"{node1} {relation} {node2}. "
        
        return text
    
    def get_statistics(self) -> Dict:
        """Get knowledge base statistics"""
        if not self.graph_db:
            return {"num_graphs": 0}
        
        num_nodes_list = [g.get("num_nodes", 0) for g in self.graph_db]
        num_edges_list = [g.get("num_edges", 0) for g in self.graph_db]
        
        return {
            "num_graphs": len(self.graph_db),
            "avg_nodes": np.mean(num_nodes_list),
            "avg_edges": np.mean(num_edges_list),
            "max_nodes": max(num_nodes_list),
            "max_edges": max(num_edges_list),
        }


if __name__ == "__main__":
    # Test retrieval
    retrieval = GraphRetrieval()
    
    # Create sample graphs
    sample_graphs = [
        {
            "nodes": ["dog", "person"],
            "edges": [("dog", "person", "near")],
            "node_labels": {"dog": "ANIMAL", "person": "PERSON"},
            "num_nodes": 2,
            "num_edges": 1
        },
        {
            "nodes": ["cat", "chair"],
            "edges": [("cat", "chair", "sitting_on")],
            "node_labels": {"cat": "ANIMAL", "chair": "OBJECT"},
            "num_nodes": 2,
            "num_edges": 1
        },
        {
            "nodes": ["person", "dog", "park"],
            "edges": [("person", "dog", "with"), ("dog", "park", "in")],
            "node_labels": {"person": "PERSON", "dog": "ANIMAL", "park": "LOC"},
            "num_nodes": 3,
            "num_edges": 2
        }
    ]
    
    # Add to knowledge base
    retrieval.add_graphs(sample_graphs)
    
    # Retrieve
    query_embedding = np.random.randn(512).astype(np.float32)
    results = retrieval.retrieve(query_embedding, k=2)
    
    print(f"\nRetrieved {len(results)} graphs:")
    for graph, score in results:
        print(f"  Score: {score:.3f}, Graph: {graph['nodes']}")
    
    print(f"\nStatistics: {retrieval.get_statistics()}")
