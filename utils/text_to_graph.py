"""
Text-to-Graph Conversion Module
Extracts entities and relations from image captions and builds knowledge graphs
"""

import networkx as nx
import spacy
from typing import List, Dict, Tuple, Set
import logging

logger = logging.getLogger(__name__)


class TextToGraphConverter:
    """
    Convert image captions to structured knowledge graphs
    
    Pipeline:
    1. Named Entity Recognition (NER) → Extract entities
    2. Dependency Parsing → Extract relations
    3. Build NetworkX graph
    4. Add semantic similarity edges
    """
    
    def __init__(self, model="en_core_web_sm"):
        """
        Initialize with spaCy NLP model
        
        Args:
            model: spaCy model name (install with: python -m spacy download en_core_web_sm)
        """
        logger.info(f"Loading spaCy model: {model}")
        try:
            self.nlp = spacy.load(model)
        except OSError:
            logger.error(f"Model {model} not found. Install with: python -m spacy download {model}")
            raise
        
        logger.info("✓ TextToGraphConverter initialized")
    
    def extract_entities(self, text: str) -> Dict[str, str]:
        """
        Extract named entities from text using NER
        
        Args:
            text: Caption text (e.g., "A dog sitting with a person in outdoor park")
            
        Returns:
            entities: Dict {entity_text: entity_label}
                     e.g., {"dog": "ANIMAL", "person": "PERSON", "park": "LOC"}
        """
        doc = self.nlp(text)
        entities = {}
        
        for ent in doc.ents:
            # Normalize entity (lowercase, remove articles)
            entity_key = ent.text.lower().strip()
            entity_key = entity_key.replace("a ", "").replace("an ", "").replace("the ", "")
            entities[entity_key] = ent.label_
        
        # If no entities found, extract noun chunks as fallback
        if not entities:
            for chunk in doc.noun_chunks:
                entity_key = chunk.text.lower().strip()
                entity_key = entity_key.replace("a ", "").replace("an ", "").replace("the ", "")
                entities[entity_key] = "NOUN"
        
        return entities
    
    def extract_relations(self, text: str, entities: Dict[str, str]) -> List[Tuple[str, str, str]]:
        """
        Extract relations between entities using dependency parsing
        
        Args:
            text: Caption text
            entities: Dict of extracted entities
            
        Returns:
            relations: List of (entity1, relation_type, entity2)
                      e.g., [("dog", "sitting", "person"), ("person", "in", "park")]
        """
        doc = self.nlp(text)
        relations = []
        
        for token in doc:
            # Look for verb or preposition relations
            if token.pos_ in ["VERB", "ADP"]:
                # Find subject and object
                head = token.head.text.lower()
                dependent = token.text.lower()
                
                # Check if these involve our entities
                for entity in entities.keys():
                    if entity in head or entity in token.head.subtree:
                        for other_entity in entities.keys():
                            if other_entity != entity and (other_entity in dependent or 
                                                          any(other_entity in child.text.lower() 
                                                             for child in token.children)):
                                relations.append((entity, token.lemma_, other_entity))
        
        # Fallback: Extract copular relations
        if not relations:
            for token in doc:
                if token.dep_ == "nsubj" and token.head.pos_ == "VERB":
                    subj = token.text.lower()
                    verb = token.head.lemma_
                    obj = token.head.text.lower()
                    
                    subj_key = next((k for k in entities.keys() if k in subj), None)
                    obj_key = next((k for k in entities.keys() if k in obj), None)
                    
                    if subj_key and obj_key:
                        relations.append((subj_key, verb, obj_key))
        
        return list(set(relations))  # Remove duplicates
    
    def build_graph(self, text: str) -> nx.DiGraph:
        """
        Build a knowledge graph from caption text
        
        Args:
            text: Caption (e.g., "A dog sitting with a person in outdoor park")
            
        Returns:
            graph: NetworkX directed graph
                  - Nodes: entities
                  - Edges: relations with relation type as attribute
        """
        # Step 1: Extract entities
        entities = self.extract_entities(text)
        
        if not entities:
            logger.warning(f"No entities found in: {text}")
            return nx.DiGraph()
        
        # Step 2: Extract relations
        relations = self.extract_relations(text, entities)
        
        # Step 3: Build graph
        graph = nx.DiGraph()
        
        # Add nodes
        for entity in entities.keys():
            graph.add_node(entity, label=entities[entity])
        
        # Add edges (relations)
        for entity1, relation, entity2 in relations:
            if entity1 in entities and entity2 in entities:
                graph.add_edge(entity1, entity2, relation=relation)
        
        return graph
    
    def graph_to_dict(self, graph: nx.DiGraph) -> Dict:
        """
        Convert NetworkX graph to serializable dictionary
        
        Args:
            graph: NetworkX graph
            
        Returns:
            graph_dict: {
                "nodes": ["dog", "person", "park"],
                "edges": [("dog", "person", "sitting"), ...],
                "node_labels": {"dog": "ANIMAL", ...}
            }
        """
        return {
            "nodes": list(graph.nodes()),
            "edges": [(u, v, graph[u][v].get("relation", "related")) for u, v in graph.edges()],
            "node_labels": {node: graph.nodes[node].get("label", "NOUN") for node in graph.nodes()},
            "num_nodes": graph.number_of_nodes(),
            "num_edges": graph.number_of_edges(),
        }
    
    def text_to_graph_dict(self, text: str) -> Dict:
        """
        End-to-end conversion: text → graph → dict
        
        Args:
            text: Caption
            
        Returns:
            graph_dict: Serializable graph representation
        """
        graph = self.build_graph(text)
        return self.graph_to_dict(graph)
    
    def visualize_graph(self, graph: nx.DiGraph, figsize=(8, 6)):
        """
        Visualize knowledge graph (for debugging)
        
        Args:
            graph: NetworkX graph
            figsize: Figure size
        """
        try:
            import matplotlib.pyplot as plt
            
            pos = nx.spring_layout(graph, k=2, iterations=50)
            
            plt.figure(figsize=figsize)
            nx.draw_networkx_nodes(graph, pos, node_color='lightblue', node_size=1500)
            nx.draw_networkx_labels(graph, pos, font_size=10)
            nx.draw_networkx_edges(graph, pos, edge_color='gray', arrows=True, arrowsize=20)
            
            # Edge labels
            edge_labels = {(u, v): graph[u][v].get("relation", "") for u, v in graph.edges()}
            nx.draw_networkx_edge_labels(graph, pos, edge_labels, font_size=8)
            
            plt.axis("off")
            plt.tight_layout()
            return plt
        except ImportError:
            logger.warning("Matplotlib not installed, skipping visualization")
            return None


# Test the converter
if __name__ == "__main__":
    converter = TextToGraphConverter()
    
    # Test captions
    captions = [
        "A dog sitting with a person in outdoor park",
        "Person holding a cat near a tree",
        "Two dogs playing together in grass"
    ]
    
    for caption in captions:
        print(f"\nCaption: {caption}")
        graph_dict = converter.text_to_graph_dict(caption)
        print(f"Nodes: {graph_dict['nodes']}")
        print(f"Edges: {graph_dict['edges']}")
        print(f"Graph size: {graph_dict['num_nodes']} nodes, {graph_dict['num_edges']} edges")
