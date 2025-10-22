"""
Embedding generation and FAISS indexing for StudyMate.
Handles text embedding creation and vector similarity search.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple, Optional
import logging
import pickle
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingManager:
    """Manages text embeddings and FAISS vector search."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding manager.
        
        Args:
            model_name: Name of the SentenceTransformer model to use
        """
        self.model_name = model_name
        self.model = None
        self.index = None
        self.chunks = []
        self.dimension = None
        
    def load_model(self):
        """Load the SentenceTransformer model."""
        try:
            logger.info(f"Loading SentenceTransformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully. Embedding dimension: {self.dimension}")
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {str(e)}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Numpy array of embeddings
        """
        if self.model is None:
            self.load_model()
        
        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            embeddings = self.model.encode(texts, show_progress_bar=True)
            logger.info(f"Generated embeddings with shape: {embeddings.shape}")
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise
    
    def build_faiss_index(self, chunks: List[Dict], embeddings: np.ndarray):
        """
        Build FAISS index from embeddings and store chunks.
        
        Args:
            chunks: List of chunk dictionaries
            embeddings: Numpy array of embeddings
        """
        try:
            # Store chunks
            self.chunks = chunks
            
            # Create FAISS index
            self.dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add embeddings to index
            self.index.add(embeddings.astype('float32'))
            
            logger.info(f"FAISS index built with {self.index.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Error building FAISS index: {str(e)}")
            raise
    
    def search_similar_chunks(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """
        Search for similar chunks using FAISS.
        
        Args:
            query: Query text
            top_k: Number of top results to return
            
        Returns:
            List of tuples (chunk_dict, similarity_score)
        """
        if self.index is None or self.model is None:
            raise ValueError("Index or model not initialized. Call build_faiss_index first.")
        
        try:
            # Generate query embedding
            query_embedding = self.model.encode([query])
            faiss.normalize_L2(query_embedding)
            
            # Search index
            scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
            
            # Get results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.chunks):  # Valid index
                    chunk = self.chunks[idx]
                    results.append((chunk, float(score)))
            
            logger.info(f"Found {len(results)} similar chunks for query")
            return results
            
        except Exception as e:
            logger.error(f"Error searching similar chunks: {str(e)}")
            raise
    
    def save_index(self, index_path: str, chunks_path: str):
        """
        Save FAISS index and chunks to disk.
        
        Args:
            index_path: Path to save FAISS index
            chunks_path: Path to save chunks data
        """
        try:
            if self.index is not None:
                faiss.write_index(self.index, index_path)
                logger.info(f"FAISS index saved to {index_path}")
            
            if self.chunks:
                with open(chunks_path, 'wb') as f:
                    pickle.dump(self.chunks, f)
                logger.info(f"Chunks data saved to {chunks_path}")
                
        except Exception as e:
            logger.error(f"Error saving index: {str(e)}")
            raise
    
    def load_index(self, index_path: str, chunks_path: str):
        """
        Load FAISS index and chunks from disk.
        
        Args:
            index_path: Path to FAISS index file
            chunks_path: Path to chunks data file
        """
        try:
            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)
                self.dimension = self.index.d
                logger.info(f"FAISS index loaded from {index_path}")
            
            if os.path.exists(chunks_path):
                with open(chunks_path, 'rb') as f:
                    self.chunks = pickle.load(f)
                logger.info(f"Chunks data loaded from {chunks_path}")
            
            # Load model if not already loaded
            if self.model is None:
                self.load_model()
                
        except Exception as e:
            logger.error(f"Error loading index: {str(e)}")
            raise
    
    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict]:
        """
        Get chunk by its ID.
        
        Args:
            chunk_id: ID of the chunk
            
        Returns:
            Chunk dictionary or None if not found
        """
        for chunk in self.chunks:
            if chunk.get('chunk_id') == chunk_id:
                return chunk
        return None
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the current index.
        
        Returns:
            Dictionary with index statistics
        """
        stats = {
            'total_chunks': len(self.chunks),
            'index_size': self.index.ntotal if self.index else 0,
            'embedding_dimension': self.dimension,
            'model_name': self.model_name
        }
        
        if self.chunks:
            # Get unique filenames
            filenames = set(chunk.get('filename', 'unknown') for chunk in self.chunks)
            stats['unique_files'] = len(filenames)
            stats['files'] = list(filenames)
        
        return stats

def create_embeddings_from_chunks(chunks: List[Dict], model_name: str = "all-MiniLM-L6-v2") -> EmbeddingManager:
    """
    Create embeddings and FAISS index from chunks.
    
    Args:
        chunks: List of chunk dictionaries
        model_name: Name of the SentenceTransformer model
        
    Returns:
        Initialized EmbeddingManager instance
    """
    if not chunks:
        raise ValueError("No chunks provided for embedding creation")
    
    # Initialize embedding manager
    embedding_manager = EmbeddingManager(model_name)
    
    # Extract texts from chunks
    texts = [chunk['text'] for chunk in chunks]
    
    # Generate embeddings
    embeddings = embedding_manager.generate_embeddings(texts)
    
    # Build FAISS index
    embedding_manager.build_faiss_index(chunks, embeddings)
    
    return embedding_manager


