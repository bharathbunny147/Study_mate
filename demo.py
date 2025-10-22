"""
Demo script for StudyMate.
Shows how to use the system programmatically without the Streamlit UI.
"""

import os
import sys
from typing import List

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pdf_utils import process_multiple_pdfs
from embeddings import create_embeddings_from_chunks
from retrieval import create_retrieval_pipeline, QueryProcessor
from llm import create_llm_manager

def demo_with_sample_text():
    """Demo the system with sample text instead of PDF files."""
    print("🚀 StudyMate Demo")
    print("=" * 50)
    
    # Create sample text content
    sample_text = """
    Introduction to Machine Learning
    
    Machine Learning (ML) is a subset of artificial intelligence (AI) that focuses on the development 
    of algorithms and statistical models that enable computer systems to improve their performance 
    on a specific task through experience, without being explicitly programmed.
    
    Types of Machine Learning:
    
    1. Supervised Learning: Uses labeled training data to learn a mapping from inputs to outputs.
       Examples include classification and regression tasks.
    
    2. Unsupervised Learning: Finds hidden patterns in data without labeled examples.
       Examples include clustering and dimensionality reduction.
    
    3. Reinforcement Learning: Learns through interaction with an environment, receiving rewards 
       or penalties for actions taken.
    
    Applications of Machine Learning:
    - Image recognition and computer vision
    - Natural language processing
    - Recommendation systems
    - Fraud detection
    - Medical diagnosis
    - Autonomous vehicles
    
    Deep Learning is a subset of machine learning that uses artificial neural networks with 
    multiple layers to model and understand complex patterns in data. It has been particularly 
    successful in areas such as image recognition, natural language processing, and speech recognition.
    """
    
    # Save sample text to a temporary file
    with open("sample_demo.txt", "w", encoding="utf-8") as f:
        f.write(sample_text)
    
    try:
        print("📄 Processing sample text...")
        
        # Process the text as if it were a PDF
        from pdf_utils import PDFProcessor
        processor = PDFProcessor(chunk_size=100, chunk_overlap=20)
        chunks = processor.create_chunks(sample_text, "sample_demo.txt")
        
        print(f"✅ Created {len(chunks)} chunks from sample text")
        
        # Create embeddings
        print("🧠 Creating embeddings...")
        embedding_manager = create_embeddings_from_chunks(chunks)
        print(f"✅ Created embeddings with dimension {embedding_manager.dimension}")
        
        # Create retrieval pipeline
        print("🔍 Setting up retrieval pipeline...")
        retrieval_pipeline = create_retrieval_pipeline(embedding_manager, top_k=2)
        print("✅ Retrieval pipeline ready")
        
        # Create LLM manager
        print("🤖 Initializing LLM manager...")
        llm_manager = create_llm_manager()
        print("✅ LLM manager ready")
        
        # Demo questions
        demo_questions = [
            "What is machine learning?",
            "What are the types of machine learning?",
            "What is deep learning?",
            "What are some applications of machine learning?"
        ]
        
        print("\n" + "=" * 50)
        print("💬 Demo Q&A Session")
        print("=" * 50)
        
        for i, question in enumerate(demo_questions, 1):
            print(f"\nQ{i}: {question}")
            
            # Validate query
            is_valid, error = QueryProcessor.validate_query(question)
            if not is_valid:
                print(f"❌ Invalid query: {error}")
                continue
            
            # Get context and referenced chunks
            context, referenced_chunks = retrieval_pipeline.search_and_format(question)
            
            print(f"📚 Found {len(referenced_chunks)} relevant chunks")
            for j, chunk in enumerate(referenced_chunks, 1):
                print(f"   Chunk {j}: {chunk['filename']} (Score: {chunk['similarity_score']:.3f})")
            
            # Generate answer (this will show the fallback message since Watsonx isn't configured)
            response_data = llm_manager.process_question(context, question, referenced_chunks)
            
            print(f"A{i}: {response_data['answer']}")
            
            if not response_data['success']:
                print(f"   Note: {response_data['error']}")
        
        print("\n" + "=" * 50)
        print("📊 Session Statistics")
        print("=" * 50)
        
        # Show stats
        stats = embedding_manager.get_stats()
        print(f"Total chunks: {stats['total_chunks']}")
        print(f"Unique files: {stats['unique_files']}")
        print(f"Model used: {stats['model_name']}")
        print(f"Embedding dimension: {stats['embedding_dimension']}")
        
        # Show conversation history
        history = llm_manager.get_conversation_history()
        print(f"Questions asked: {len(history)}")
        
        print("\n" + "=" * 50)
        print("🎉 Demo completed successfully!")
        print("\nTo use with real PDFs and Watsonx API:")
        print("1. Edit .env file with your IBM Watsonx credentials")
        print("2. Run: streamlit run app.py")
        print("3. Upload PDF files and start asking questions!")
        
    except Exception as e:
        print(f"❌ Demo failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up
        try:
            os.unlink("sample_demo.txt")
        except:
            pass

if __name__ == "__main__":
    demo_with_sample_text()
