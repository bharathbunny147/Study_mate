"""
PDF processing utilities for StudyMate.
Handles PDF text extraction and chunking with overlapping segments.
"""

import fitz  # PyMuPDF
import re
from typing import List, Dict, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFProcessor:
    """Handles PDF text extraction and chunking operations."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        """
        Initialize PDF processor.
        
        Args:
            chunk_size: Size of each text chunk in words
            chunk_overlap: Number of overlapping words between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as a single string
        """
        try:
            doc = fitz.open(pdf_path)
            text = ""
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                page_text = page.get_text()
                text += page_text + "\n"
            
            doc.close()
            logger.info(f"Successfully extracted text from {pdf_path}")
            return text
            
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {str(e)}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers (basic patterns)
        text = re.sub(r'^\d+\s*$', '', text, flags=re.MULTILINE)
        
        # Remove excessive newlines
        text = re.sub(r'\n+', '\n', text)
        
        return text.strip()
    
    def split_into_words(self, text: str) -> List[str]:
        """
        Split text into words for chunking.
        
        Args:
            text: Input text
            
        Returns:
            List of words
        """
        # Simple word splitting - can be enhanced with more sophisticated tokenization
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def create_chunks(self, text: str, filename: str) -> List[Dict[str, any]]:
        """
        Create overlapping chunks from text.
        
        Args:
            text: Input text to chunk
            filename: Source filename for metadata
            
        Returns:
            List of chunk dictionaries with text, metadata, and word count
        """
        cleaned_text = self.clean_text(text)
        words = self.split_into_words(cleaned_text)
        
        chunks = []
        start_idx = 0
        
        while start_idx < len(words):
            # Get chunk words
            end_idx = min(start_idx + self.chunk_size, len(words))
            chunk_words = words[start_idx:end_idx]
            
            # Convert back to text
            chunk_text = ' '.join(chunk_words)
            
            # Skip very short chunks
            if len(chunk_words) < 50:  # Minimum chunk size
                start_idx += self.chunk_size - self.chunk_overlap
                continue
            
            chunk_data = {
                'text': chunk_text,
                'filename': filename,
                'chunk_id': len(chunks),
                'word_count': len(chunk_words),
                'start_word_idx': start_idx,
                'end_word_idx': end_idx
            }
            
            chunks.append(chunk_data)
            
            # Move to next chunk with overlap
            start_idx += self.chunk_size - self.chunk_overlap
        
        logger.info(f"Created {len(chunks)} chunks from {filename}")
        return chunks
    
    def process_pdf(self, pdf_path: str) -> List[Dict[str, any]]:
        """
        Complete PDF processing pipeline.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of processed chunks
        """
        try:
            # Extract text
            text = self.extract_text_from_pdf(pdf_path)
            
            if not text.strip():
                raise ValueError(f"No text found in PDF: {pdf_path}")
            
            # Create chunks
            filename = pdf_path.split('/')[-1] if '/' in pdf_path else pdf_path.split('\\')[-1]
            chunks = self.create_chunks(text, filename)
            
            if not chunks:
                raise ValueError(f"No valid chunks created from PDF: {pdf_path}")
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {str(e)}")
            raise

def process_multiple_pdfs(pdf_paths: List[str], chunk_size: int = 500, chunk_overlap: int = 100) -> List[Dict[str, any]]:
    """
    Process multiple PDF files and return combined chunks.
    
    Args:
        pdf_paths: List of PDF file paths
        chunk_size: Size of each chunk in words
        chunk_overlap: Number of overlapping words between chunks
        
    Returns:
        Combined list of chunks from all PDFs
    """
    processor = PDFProcessor(chunk_size, chunk_overlap)
    all_chunks = []
    
    for pdf_path in pdf_paths:
        try:
            chunks = processor.process_pdf(pdf_path)
            all_chunks.extend(chunks)
            logger.info(f"Successfully processed {pdf_path}")
        except Exception as e:
            logger.error(f"Failed to process {pdf_path}: {str(e)}")
            # Continue with other PDFs even if one fails
            continue
    
    logger.info(f"Total chunks created: {len(all_chunks)}")
    return all_chunks

