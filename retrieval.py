"""
Retrieval pipeline for StudyMate.
Handles semantic search and context construction for Q&A.
"""

from typing import List, Dict, Tuple, Optional
import logging
from embeddings import EmbeddingManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RetrievalPipeline:
    """Handles semantic search and context retrieval for Q&A."""
    
    def __init__(self, embedding_manager: EmbeddingManager, top_k: int = 3):
        """
        Initialize retrieval pipeline.
        
        Args:
            embedding_manager: Initialized EmbeddingManager instance
            top_k: Number of top chunks to retrieve
        """
        self.embedding_manager = embedding_manager
        self.top_k = top_k
    
    def retrieve_relevant_chunks(self, query: str) -> List[Tuple[Dict, float]]:
        """
        Retrieve relevant chunks for a given query.
        
        Args:
            query: User's question/query
            
        Returns:
            List of tuples (chunk_dict, similarity_score)
        """
        try:
            if not query.strip():
                raise ValueError("Query cannot be empty")
            
            logger.info(f"Retrieving relevant chunks for query: {query[:100]}...")
            
            # Search for similar chunks
            results = self.embedding_manager.search_similar_chunks(query, self.top_k)
            
            if not results:
                logger.warning("No relevant chunks found for query")
                return []
            
            # Log retrieval results
            for i, (chunk, score) in enumerate(results):
                logger.info(f"Chunk {i+1}: Score={score:.4f}, File={chunk.get('filename', 'unknown')}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving chunks: {str(e)}")
            raise
    
    def construct_context(self, query: str, retrieved_chunks: List[Tuple[Dict, float]]) -> str:
        """
        Construct context from retrieved chunks for LLM prompt.
        
        Args:
            query: User's question
            retrieved_chunks: List of retrieved chunks with scores
            
        Returns:
            Formatted context string
        """
        if not retrieved_chunks:
            return "No relevant information found in the uploaded documents."
        
        context_parts = []
        
        for i, (chunk, score) in enumerate(retrieved_chunks, 1):
            chunk_text = chunk.get('text', '')
            filename = chunk.get('filename', 'unknown')
            chunk_id = chunk.get('chunk_id', i)
            
            # Format chunk with metadata
            chunk_context = f"[Source {i} - {filename}]\n{chunk_text}\n"
            context_parts.append(chunk_context)
        
        # Combine all chunks
        full_context = "\n".join(context_parts)
        
        logger.info(f"Constructed context with {len(retrieved_chunks)} chunks")
        return full_context
    
    def format_referenced_chunks(self, retrieved_chunks: List[Tuple[Dict, float]]) -> List[Dict]:
        """
        Format retrieved chunks for display in UI.
        
        Args:
            retrieved_chunks: List of retrieved chunks with scores
            
        Returns:
            List of formatted chunk dictionaries for UI display
        """
        formatted_chunks = []
        
        for i, (chunk, score) in enumerate(retrieved_chunks, 1):
            formatted_chunk = {
                'id': i,
                'chunk_id': chunk.get('chunk_id', i),
                'filename': chunk.get('filename', 'unknown'),
                'text': chunk.get('text', ''),
                'similarity_score': round(score, 4),
                'word_count': chunk.get('word_count', 0)
            }
            formatted_chunks.append(formatted_chunk)
        
        return formatted_chunks
    
    def search_and_format(self, query: str) -> Tuple[str, List[Dict]]:
        """
        Complete search and formatting pipeline.
        
        Args:
            query: User's question
            
        Returns:
            Tuple of (context_string, formatted_chunks_for_ui)
        """
        try:
            # Retrieve relevant chunks
            retrieved_chunks = self.retrieve_relevant_chunks(query)
            
            # Construct context for LLM
            context = self.construct_context(query, retrieved_chunks)
            
            # Format chunks for UI display
            formatted_chunks = self.format_referenced_chunks(retrieved_chunks)
            
            return context, formatted_chunks
            
        except Exception as e:
            logger.error(f"Error in search and format pipeline: {str(e)}")
            raise
    
    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict]:
        """
        Get a specific chunk by its ID.
        
        Args:
            chunk_id: ID of the chunk to retrieve
            
        Returns:
            Chunk dictionary or None if not found
        """
        return self.embedding_manager.get_chunk_by_id(chunk_id)
    
    def get_retrieval_stats(self) -> Dict:
        """
        Get statistics about the retrieval system.
        
        Returns:
            Dictionary with retrieval statistics
        """
        stats = self.embedding_manager.get_stats()
        stats['top_k'] = self.top_k
        return stats

class QueryProcessor:
    """Handles query preprocessing and validation."""
    
    @staticmethod
    def preprocess_query(query: str) -> str:
        """
        Preprocess user query for better retrieval.
        
        Args:
            query: Raw user query
            
        Returns:
            Preprocessed query
        """
        if not query:
            return ""
        
        # Basic preprocessing
        query = query.strip()
        
        # Remove excessive whitespace
        import re
        query = re.sub(r'\s+', ' ', query)
        
        return query
    
    @staticmethod
    def validate_query(query: str) -> Tuple[bool, str]:
        """
        Validate user query.
        
        Args:
            query: User query to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not query:
            return False, "Query cannot be empty"
        
        if len(query.strip()) < 3:
            return False, "Query must be at least 3 characters long"
        
        if len(query) > 1000:
            return False, "Query is too long (maximum 1000 characters)"
        
        return True, ""

def create_retrieval_pipeline(embedding_manager: EmbeddingManager, top_k: int = 3) -> RetrievalPipeline:
    """
    Create a retrieval pipeline instance.
    
    Args:
        embedding_manager: Initialized EmbeddingManager
        top_k: Number of top chunks to retrieve
        
    Returns:
        Initialized RetrievalPipeline instance
    """
    return RetrievalPipeline(embedding_manager, top_k)


