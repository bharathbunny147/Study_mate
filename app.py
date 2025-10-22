"""
StudyMate - AI-Powered PDF-Based Q&A System
Main Streamlit application for PDF upload, processing, and Q&A.
"""

import streamlit as st
import os
import tempfile
from typing import List, Dict, Optional
import logging

# Import our custom modules
from pdf_utils import process_multiple_pdfs
from embeddings import create_embeddings_from_chunks
from retrieval import create_retrieval_pipeline, QueryProcessor
from llm import create_llm_manager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="StudyMate - AI PDF Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.375rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.375rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .chunk-box {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.375rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables."""
    if 'embedding_manager' not in st.session_state:
        st.session_state.embedding_manager = None
    if 'retrieval_pipeline' not in st.session_state:
        st.session_state.retrieval_pipeline = None
    if 'llm_manager' not in st.session_state:
        st.session_state.llm_manager = create_llm_manager()
    if 'pdfs_processed' not in st.session_state:
        st.session_state.pdfs_processed = False
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []

def save_uploaded_files(uploaded_files: List) -> List[str]:
    """
    Save uploaded files to temporary directory.
    
    Args:
        uploaded_files: List of uploaded file objects
        
    Returns:
        List of temporary file paths
    """
    temp_paths = []
    temp_dir = tempfile.mkdtemp()
    
    for uploaded_file in uploaded_files:
        temp_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        temp_paths.append(temp_path)
    
    return temp_paths

def process_uploaded_pdfs(uploaded_files: List) -> bool:
    """
    Process uploaded PDF files and create embeddings.
    
    Args:
        uploaded_files: List of uploaded file objects
        
    Returns:
        True if processing successful, False otherwise
    """
    try:
        with st.spinner("Processing PDFs and creating embeddings..."):
            # Save uploaded files
            temp_paths = save_uploaded_files(uploaded_files)
            
            # Process PDFs
            chunks = process_multiple_pdfs(temp_paths)
            
            if not chunks:
                st.error("No valid chunks could be created from the uploaded PDFs.")
                return False
            
            # Create embeddings
            embedding_manager = create_embeddings_from_chunks(chunks)
            
            # Create retrieval pipeline
            retrieval_pipeline = create_retrieval_pipeline(embedding_manager)
            
            # Store in session state
            st.session_state.embedding_manager = embedding_manager
            st.session_state.retrieval_pipeline = retrieval_pipeline
            st.session_state.pdfs_processed = True
            st.session_state.uploaded_files = [f.name for f in uploaded_files]
            
            # Clean up temporary files
            for temp_path in temp_paths:
                try:
                    os.unlink(temp_path)
                except:
                    pass
            
            return True
            
    except Exception as e:
        st.error(f"Error processing PDFs: {str(e)}")
        logger.error(f"Error processing PDFs: {str(e)}")
        return False

def display_qa_interface():
    """Display the Q&A interface."""
    st.markdown('<div class="section-header">Ask Questions About Your Documents</div>', unsafe_allow_html=True)
    
    # Question input
    question = st.text_area(
        "Enter your question:",
        placeholder="What is the main topic discussed in the documents?",
        height=100
    )
    
    col1, col2 = st.columns([1, 4])
    
    with col1:
        ask_button = st.button("Ask Question", type="primary")
    
    with col2:
        if st.button("Clear History"):
            st.session_state.llm_manager.clear_history()
            st.rerun()
    
    if ask_button and question:
        # Validate query
        is_valid, error_msg = QueryProcessor.validate_query(question)
        
        if not is_valid:
            st.error(error_msg)
            return
        
        # Process question
        with st.spinner("Searching documents and generating answer..."):
            try:
                # Get context and referenced chunks
                context, referenced_chunks = st.session_state.retrieval_pipeline.search_and_format(question)
                
                # Generate answer
                response_data = st.session_state.llm_manager.process_question(
                    context, question, referenced_chunks
                )
                
                # Display answer
                st.markdown("### Answer:")
                st.write(response_data['answer'])
                
                # Display referenced chunks
                if referenced_chunks:
                    with st.expander("Referenced Paragraphs", expanded=False):
                        for chunk in referenced_chunks:
                            st.markdown(f"""
                            <div class="chunk-box">
                                <strong>Source {chunk['id']}: {chunk['filename']}</strong><br>
                                <small>Similarity Score: {chunk['similarity_score']} | Words: {chunk['word_count']}</small><br><br>
                                {chunk['text']}
                            </div>
                            """, unsafe_allow_html=True)
                
                # Show error if any
                if not response_data['success'] and response_data['error']:
                    st.warning(f"Note: {response_data['error']}")
                
            except Exception as e:
                st.error(f"Error processing question: {str(e)}")
                logger.error(f"Error processing question: {str(e)}")

def display_conversation_history():
    """Display conversation history."""
    history = st.session_state.llm_manager.get_conversation_history()
    
    if not history:
        return
    
    st.markdown('<div class="section-header">Conversation History</div>', unsafe_allow_html=True)
    
    # Download button
    if st.button("Download Q&A History as .txt"):
        history_text = st.session_state.llm_manager.export_history_as_text()
        st.download_button(
            label="Download History",
            data=history_text,
            file_name="studymate_history.txt",
            mime="text/plain"
        )
    
    # Display history
    for i, entry in enumerate(reversed(history), 1):
        with st.expander(f"Q{i}: {entry['question'][:100]}...", expanded=False):
            st.write(f"**Question:** {entry['question']}")
            st.write(f"**Answer:** {entry['answer']}")
            st.write(f"**Timestamp:** {entry['timestamp']}")
            
            if entry.get('referenced_chunks'):
                st.write("**Referenced Sources:**")
                for chunk in entry['referenced_chunks']:
                    st.write(f"- {chunk['filename']} (Score: {chunk['similarity_score']})")

def display_sidebar():
    """Display sidebar with system information."""
    with st.sidebar:
        st.markdown("## 📚 StudyMate")
        st.markdown("AI-Powered PDF Q&A System")
        
        st.markdown("---")
        
        # System status
        if st.session_state.pdfs_processed:
            st.success("✅ PDFs Processed")
            st.write(f"**Files:** {len(st.session_state.uploaded_files)}")
            for filename in st.session_state.uploaded_files:
                st.write(f"• {filename}")
            
            # Show stats
            if st.session_state.embedding_manager:
                stats = st.session_state.embedding_manager.get_stats()
                st.markdown("**System Stats:**")
                st.write(f"• Total Chunks: {stats['total_chunks']}")
                st.write(f"• Unique Files: {stats['unique_files']}")
                st.write(f"• Model: {stats['model_name']}")
        else:
            st.info("📁 Upload PDFs to get started")
        
        st.markdown("---")
        
        # Instructions
        st.markdown("### How to Use:")
        st.markdown("""
        1. **Upload PDFs** - Drag and drop your PDF files
        2. **Ask Questions** - Type questions about the content
        3. **View Answers** - Get AI-powered responses with sources
        4. **Check History** - Review your Q&A session
        5. **Download** - Save your conversation history
        """)
        
        st.markdown("---")
        
        # Environment check
        st.markdown("### System Status:")
        api_key = os.getenv('WATSONX_API_KEY')
        project_id = os.getenv('WATSONX_PROJECT_ID')
        
        if api_key and project_id:
            st.success("✅ Watsonx API Configured")
        else:
            st.error("❌ Watsonx API Not Configured")
            st.markdown("Set environment variables:")
            st.code("""
WATSONX_API_KEY=your_key
WATSONX_PROJECT_ID=your_project_id
            """)

def main():
    """Main application function."""
    # Initialize session state
    initialize_session_state()
    
    # Display header
    st.markdown('<div class="main-header">📚 StudyMate</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered PDF-Based Q&A System</p>', unsafe_allow_html=True)
    
    # Display sidebar
    display_sidebar()
    
    # Main content area
    if not st.session_state.pdfs_processed:
        # PDF Upload Section
        st.markdown('<div class="section-header">Upload PDF Documents</div>', unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF files to analyze"
        )
        
        if uploaded_files:
            if st.button("Process PDFs", type="primary"):
                success = process_uploaded_pdfs(uploaded_files)
                if success:
                    st.success("✅ PDFs processed successfully! You can now ask questions.")
                    st.rerun()
    
    else:
        # Q&A Interface
        display_qa_interface()
        
        # Conversation History
        display_conversation_history()

if __name__ == "__main__":
    main()
