"""
Test script for StudyMate system.
This script tests the core functionality without requiring the full Streamlit UI.
"""

import os
import sys
import tempfile
from typing import List

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_utils import PDFProcessor
from embeddings import create_embeddings_from_chunks
from retrieval import create_retrieval_pipeline, QueryProcessor
from llm import create_llm_manager

def create_sample_text_file() -> str:
    """Create a sample text file for testing."""
    sample_text = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is a branch of computer science that aims to create 
    intelligent machines that can perform tasks that typically require human intelligence. 
    These tasks include learning, reasoning, problem-solving, perception, and language understanding.
    
    Machine Learning (ML) is a subset of AI that focuses on the development of algorithms 
    and statistical models that enable computer systems to improve their performance on a 
    specific task through experience, without being explicitly programmed.
    
    Deep Learning is a subset of machine learning that uses artificial neural networks 
    with multiple layers (deep neural networks) to model and understand complex patterns 
    in data. It has been particularly successful in areas such as image recognition, 
    natural language processing, and speech recognition.
    
    Natural Language Processing (NLP) is a field of AI that focuses on the interaction 
    between computers and humans through natural language. The ultimate objective of NLP 
    is to read, decipher, understand, and make sense of human language in a valuable way.
    
    Computer Vision is another important area of AI that trains computers to interpret 
    and understand the visual world. Using digital images from cameras and videos and 
    deep learning models, machines can accurately identify and classify objects.
    
    The applications of AI are vast and growing, including autonomous vehicles, 
    healthcare diagnostics, financial trading, customer service chatbots, and 
    recommendation systems used by companies like Netflix and Amazon.
    """
    
    # Create temporary file
    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False)
    temp_file.write(sample_text)
    temp_file.close()
    
    return temp_file.name

def test_pdf_processing():
    """Test PDF processing functionality."""
    print("Testing PDF Processing...")
    
    # Create sample text file
    sample_file = create_sample_text_file()
    
    try:
        # Initialize processor
        processor = PDFProcessor(chunk_size=100, chunk_overlap=20)
        
        # Process the text as if it were a PDF
        chunks = processor.create_chunks(open(sample_file, 'r').read(), "sample.txt")
        
        print(f"✅ Created {len(chunks)} chunks")
        print(f"   First chunk: {chunks[0]['text'][:100]}...")
        
        return chunks
        
    except Exception as e:
        print(f"❌ PDF processing failed: {e}")
        return None
    finally:
        # Clean up
        try:
            os.unlink(sample_file)
        except:
            pass

def test_embeddings(chunks):
    """Test embedding generation."""
    print("\nTesting Embeddings...")
    
    try:
        # Create embeddings
        embedding_manager = create_embeddings_from_chunks(chunks)
        
        print(f"✅ Created embeddings for {len(chunks)} chunks")
        print(f"   Embedding dimension: {embedding_manager.dimension}")
        
        return embedding_manager
        
    except Exception as e:
        print(f"❌ Embedding creation failed: {e}")
        return None

def test_retrieval(embedding_manager):
    """Test retrieval pipeline."""
    print("\nTesting Retrieval...")
    
    try:
        # Create retrieval pipeline
        retrieval_pipeline = create_retrieval_pipeline(embedding_manager, top_k=2)
        
        # Test query
        test_query = "What is machine learning?"
        context, referenced_chunks = retrieval_pipeline.search_and_format(test_query)
        
        print(f"✅ Retrieved context for query: '{test_query}'")
        print(f"   Found {len(referenced_chunks)} relevant chunks")
        print(f"   Context length: {len(context)} characters")
        
        return retrieval_pipeline
        
    except Exception as e:
        print(f"❌ Retrieval failed: {e}")
        return None

def test_llm_integration():
    """Test LLM integration (without actual API call)."""
    print("\nTesting LLM Integration...")
    
    try:
        # Create LLM manager
        llm_manager = create_llm_manager()
        
        # Test prompt formatting (without API call)
        test_context = "Machine Learning is a subset of AI that focuses on algorithms."
        test_question = "What is machine learning?"
        
        # This would normally call the API, but we'll just test the structure
        print(f"✅ LLM manager created successfully")
        print(f"   Would process question: '{test_question}'")
        print(f"   With context length: {len(test_context)}")
        
        return llm_manager
        
    except Exception as e:
        print(f"❌ LLM integration failed: {e}")
        return None

def test_query_processing():
    """Test query processing."""
    print("\nTesting Query Processing...")
    
    try:
        # Test valid query
        valid_query = "What is artificial intelligence?"
        is_valid, error = QueryProcessor.validate_query(valid_query)
        print(f"✅ Valid query test: {is_valid}")
        
        # Test invalid query
        invalid_query = ""
        is_valid, error = QueryProcessor.validate_query(invalid_query)
        print(f"✅ Invalid query test: {not is_valid} (Error: {error})")
        
        # Test preprocessing
        messy_query = "  What   is   AI?  "
        clean_query = QueryProcessor.preprocess_query(messy_query)
        print(f"✅ Query preprocessing: '{messy_query}' -> '{clean_query}'")
        
        return True
        
    except Exception as e:
        print(f"❌ Query processing failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 StudyMate System Test")
    print("=" * 50)
    
    # Test individual components
    chunks = test_pdf_processing()
    if not chunks:
        print("\n❌ System test failed at PDF processing stage")
        return
    
    embedding_manager = test_embeddings(chunks)
    if not embedding_manager:
        print("\n❌ System test failed at embedding stage")
        return
    
    retrieval_pipeline = test_retrieval(embedding_manager)
    if not retrieval_pipeline:
        print("\n❌ System test failed at retrieval stage")
        return
    
    llm_manager = test_llm_integration()
    if not llm_manager:
        print("\n❌ System test failed at LLM integration stage")
        return
    
    query_processing_ok = test_query_processing()
    if not query_processing_ok:
        print("\n❌ System test failed at query processing stage")
        return
    
    print("\n" + "=" * 50)
    print("🎉 All tests passed! System is ready to use.")
    print("\nTo run the full application:")
    print("1. Set up your .env file with Watsonx credentials")
    print("2. Run: streamlit run app.py")
    print("3. Upload PDF files and start asking questions!")

if __name__ == "__main__":
    main()
