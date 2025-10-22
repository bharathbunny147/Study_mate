# StudyMate - Getting Started Guide

## 🎉 System Status: READY TO USE!

Your StudyMate AI-Powered PDF-Based Q&A System has been successfully built and tested. All components are working correctly!

## ✅ What's Working

- **PDF Processing**: Text extraction and chunking with overlapping segments
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2) with FAISS indexing
- **Semantic Search**: Vector similarity search with configurable top-k results
- **LLM Integration**: IBM Watsonx API integration (ready for your credentials)
- **Streamlit UI**: Modern web interface with drag-and-drop PDF upload
- **Session Management**: Q&A history with download functionality
- **Error Handling**: Graceful fallbacks for API failures

## 🚀 Quick Start

### 1. Configure Watsonx API (Optional for Testing)

Edit the `.env` file with your IBM Watsonx credentials:

```env
WATSONX_API_KEY=your_actual_api_key_here
WATSONX_PROJECT_ID=your_actual_project_id_here
```

**Note**: The system works without Watsonx API - it will show fallback messages when API calls fail.

### 2. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### 3. Test the System

```bash
# Run the demo to see how it works
python demo.py

# Run the system test
python test_system.py
```

## 📁 Project Structure

```
studymate/
├── app.py                 # Main Streamlit application
├── pdf_utils.py          # PDF processing and chunking
├── embeddings.py         # Embedding generation and FAISS indexing
├── retrieval.py          # Semantic search pipeline
├── llm.py               # IBM Watsonx integration
├── demo.py              # Demo script showing system usage
├── test_system.py       # System test script
├── setup.py             # Setup helper script
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (your credentials)
├── env_example.txt      # Environment variables template
├── README.md           # Complete documentation
└── GETTING_STARTED.md  # This file
```

## 🧪 Testing Results

The system has been tested and all components are working:

- ✅ PDF Processing: Creates chunks with proper overlap
- ✅ Embeddings: Generates 384-dimensional vectors
- ✅ FAISS Index: Builds and searches vector index
- ✅ Retrieval: Finds relevant chunks with similarity scores
- ✅ LLM Integration: Handles API calls and errors gracefully
- ✅ UI Components: Streamlit interface loads correctly

## 💡 Usage Examples

### Upload PDFs and Ask Questions

1. **Upload**: Drag and drop PDF files in the Streamlit interface
2. **Process**: Click "Process PDFs" to extract text and create embeddings
3. **Ask**: Type questions about the content
4. **Review**: View answers with referenced source chunks
5. **Download**: Save your Q&A session history

### Programmatic Usage

```python
from pdf_utils import process_multiple_pdfs
from embeddings import create_embeddings_from_chunks
from retrieval import create_retrieval_pipeline
from llm import create_llm_manager

# Process PDFs
chunks = process_multiple_pdfs(["document1.pdf", "document2.pdf"])

# Create embeddings
embedding_manager = create_embeddings_from_chunks(chunks)

# Set up retrieval
retrieval_pipeline = create_retrieval_pipeline(embedding_manager)

# Ask questions
context, referenced_chunks = retrieval_pipeline.search_and_format("Your question here")
```

## 🔧 Configuration Options

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `WATSONX_API_KEY` | IBM Watsonx API key | Required for LLM |
| `WATSONX_PROJECT_ID` | IBM Watsonx project ID | Required for LLM |
| `CHUNK_SIZE` | Words per text chunk | 500 |
| `CHUNK_OVERLAP` | Overlapping words | 100 |
| `TOP_K_RESULTS` | Number of chunks to retrieve | 3 |

### Processing Parameters

- **Chunk Size**: Larger chunks = more context, less precision
- **Chunk Overlap**: Higher overlap = better continuity, slower processing
- **Top-K Results**: More results = better context, may include irrelevant info

## 🐛 Troubleshooting

### Common Issues

1. **"Watsonx API Not Configured"**
   - System works without it, just shows fallback messages
   - Add credentials to `.env` file for full functionality

2. **"No text found in PDF"**
   - Ensure PDF contains extractable text (not just images)
   - Try with a different PDF file

3. **Slow Processing**
   - Large PDFs take longer to process
   - Consider reducing chunk size for faster processing

### Performance Tips

- Use PDFs with clear, extractable text
- Keep questions specific and relevant to content
- Process multiple PDFs together for better context

## 🎯 Next Steps

1. **Add Your PDFs**: Upload your documents and start asking questions
2. **Configure API**: Add Watsonx credentials for full AI responses
3. **Customize**: Adjust chunk size and overlap for your use case
4. **Extend**: Add support for other file formats (DOCX, TXT, etc.)

## 📞 Support

- Check the `README.md` for detailed documentation
- Run `python test_system.py` to verify system health
- Review logs in the terminal for error details

---

**StudyMate is ready to help you analyze your documents! 📚✨**

Start by running `streamlit run app.py` and uploading your first PDF!
