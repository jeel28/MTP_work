#!/usr/bin/env python3
"""
Caption-Based Retrieval Module
Retrieves relevant captions instead of graphs
"""

import numpy as np
import torch
import faiss
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class CaptionRetrieval:
    """Retrieve relevant captions for images using CLIP embeddings"""
    
    def __init__(self, embedding_dim=512, use_gpu=False):
        self.embedding_dim = embedding_dim
        self.use_gpu = use_gpu
        self.index = None
        self.captions = []
        self.embeddings = None
        
        logger.info(f"✓ CaptionRetrieval initialized (embedding_dim={embedding_dim})")
    
    def load_from_file(self, caption_kb_path):
        """Load captions and embeddings from saved KB"""
        import pickle
        
        logger.info(f"Loading caption KB from {caption_kb_path}...")
        with open(caption_kb_path, 'rb') as f:
            kb_data = pickle.load(f)
        
        self.captions = kb_data['captions']
        self.embeddings = kb_data['embeddings']
        
        self._build_index()
        logger.info(f"✓ Loaded {len(self.captions)} captions")
    
    def _build_index(self):
        """Build FAISS index from embeddings"""
        if self.embeddings is None:
            logger.warning("No embeddings to index")
            return
        
        logger.info("Building FAISS index...")
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        
        if self.use_gpu:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            except:
                logger.warning("GPU index failed, falling back to CPU")
        
        self.index.add(self.embeddings)
        logger.info(f"✓ FAISS index built with {self.index.ntotal} vectors")
    
    def retrieve(self, image_embedding: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        """
        Retrieve top-k captions similar to image embedding
        
        Args:
            image_embedding: [512] image embedding from CLIP
            k: Number of captions to retrieve
            
        Returns:
            List of (caption, similarity_score)
        """
        if self.index is None or len(self.captions) == 0:
            logger.warning("Caption KB is empty")
            return []
        
        image_embedding = np.array(image_embedding, dtype=np.float32).reshape(1, -1)
        distances, indices = self.index.search(image_embedding, min(k, len(self.captions)))
        
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.captions):
                similarity = 1.0 / (1.0 + dist)
                results.append((self.captions[int(idx)], similarity))
        
        return results
