# StudyMate - AI-Powered PDF-Based Q&A System

StudyMate is an intelligent document analysis system that allows students to upload PDF files and ask questions about their content using AI-powered natural language processing.

## Features

- **Multi-PDF Upload**: Drag-and-drop interface for uploading multiple PDF files
- **Intelligent Text Processing**: Automatic text extraction and chunking with overlapping segments
- **Semantic Search**: Advanced vector-based similarity search using SentenceTransformers
- **AI-Powered Q&A**: Integration with IBM Watsonx (Mixtral-8x7B-Instruct) for accurate answers
- **Source Citation**: Every answer includes references to the specific document chunks used
- **Session History**: Complete Q&A log with download functionality
- **Modern UI**: Clean, responsive Streamlit interface

## Tech Stack

- **Backend**: Python 3.10+, FastAPI (optional)
- **PDF Processing**: PyMuPDF (fitz) for text extraction
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
- **Vector Store**: FAISS CPU for similarity search
- **LLM**: IBM Watsonx API (mistralai/mixtral-8x7b-instruct-v01)
- **Frontend**: Streamlit for web interface
- **Environment**: python-dotenv for configuration

## Quick Start

### 1. Installation

```bash
# Clone or download the project
cd studymate

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Setup

Create a `.env` file in the project root:

```bash
# Copy the example file
cp env_example.txt .env
```

Edit `.env` with your IBM Watsonx credentials:

```env
WATSONX_API_KEY=your_api_key_here
WATSONX_PROJECT_ID=your_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com/ml/v1/text/generation?version=2024-10-01

# Optional: Customize processing parameters
CHUNK_SIZE=500
CHUNK_OVERLAP=100
TOP_K_RESULTS=3
MAX_ANSWER_LENGTH=200
```

### 3. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## Usage Guide

### 1. Upload PDFs
- Use the drag-and-drop interface to upload one or more PDF files
- Click "Process PDFs" to extract text and create embeddings
- Wait for processing to complete (progress will be shown)

### 2. Ask Questions
- Type your question in the text area
- Click "Ask Question" to get an AI-powered answer
- View the answer along with referenced source chunks

### 3. Review History
- All Q&A pairs are saved in session history
- Expand any previous question to see the full conversation
- Download the complete history as a text file

### 4. Source Verification
- Click "Referenced Paragraphs" to see the exact text chunks used
- Each chunk shows the source file, similarity score, and word count
- Verify answers by checking the original source material

## Project Structure

```
studymate/
├── app.py                 # Main Streamlit application
├── pdf_utils.py          # PDF processing and chunking
├── embeddings.py         # Embedding generation and FAISS indexing
├── retrieval.py          # Semantic search pipeline
├── llm.py               # IBM Watsonx integration
├── requirements.txt     # Python dependencies
├── env_example.txt      # Environment variables template
└── README.md           # This file
```

## Configuration Options

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `WATSONX_API_KEY` | IBM Watsonx API key | Required |
| `WATSONX_PROJECT_ID` | IBM Watsonx project ID | Required |
| `WATSONX_URL` | Watsonx API endpoint | Default URL |
| `CHUNK_SIZE` | Words per text chunk | 500 |
| `CHUNK_OVERLAP` | Overlapping words between chunks | 100 |
| `TOP_K_RESULTS` | Number of chunks to retrieve | 3 |
| `MAX_ANSWER_LENGTH` | Maximum answer length in words | 200 |

### Processing Parameters

- **Chunk Size**: Larger chunks provide more context but may reduce precision
- **Chunk Overlap**: Higher overlap ensures continuity but increases processing time
- **Top-K Results**: More results provide better context but may include irrelevant information

## API Integration

### IBM Watsonx Setup

1. Create an IBM Cloud account
2. Set up a Watsonx project
3. Get your API key and project ID
4. Configure the model: `mistralai/mixtral-8x7b-instruct-v01`

### Alternative LLM Integration

The system is designed to be modular. To use a different LLM:

1. Modify `llm.py` to implement your preferred API
2. Update the prompt formatting in `_format_prompt()`
3. Adjust the response parsing in `generate_response()`

## Limitations & Future Enhancements

### Current Limitations

- **PDF Only**: Currently supports PDF files only
- **English Text**: Optimized for English language content
- **Single Session**: History is not persisted between sessions
- **Local Processing**: All processing happens locally (no cloud storage)

### Planned Enhancements

- [ ] Support for additional file formats (DOCX, TXT, etc.)
- [ ] Multi-language support
- [ ] Persistent session storage
- [ ] Advanced chunking strategies
- [ ] User authentication and multi-user support
- [ ] API endpoints for programmatic access
- [ ] Batch processing capabilities
- [ ] Advanced analytics and insights

## Troubleshooting

### Common Issues

1. **"Watsonx API Not Configured"**
   - Ensure your `.env` file contains valid API credentials
   - Check that environment variables are loaded correctly

2. **"No text found in PDF"**
   - Verify the PDF contains extractable text (not just images)
   - Try with a different PDF file

3. **"No relevant chunks found"**
   - Your question might be too specific or unrelated to the content
   - Try rephrasing your question with different keywords

4. **Slow Processing**
   - Large PDFs take longer to process
   - Consider reducing chunk size for faster processing

### Performance Tips

- Use PDFs with clear, extractable text
- Keep questions specific and relevant to the content
- Process multiple PDFs together for better context
- Clear browser cache if the interface becomes unresponsive

## Contributing

This is an MVP (Minimum Viable Product) implementation. Contributions are welcome for:

- Bug fixes and improvements
- Additional file format support
- Enhanced UI/UX features
- Performance optimizations
- Documentation improvements

## License

This project is provided as-is for educational and research purposes.

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the logs in the terminal/console
3. Ensure all dependencies are correctly installed
4. Verify your IBM Watsonx API credentials

---

**StudyMate** - Making document analysis intelligent and accessible! 📚✨
