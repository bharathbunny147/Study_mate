"""
IBM Watsonx LLM integration for StudyMate.
Handles API calls to Watsonx and prompt formatting.
"""

import requests
import json
import os
from typing import Dict, Optional, List
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WatsonxClient:
    """Client for IBM Watsonx API integration."""
    
    def __init__(self):
        """Initialize Watsonx client with environment variables."""
        self.api_key = os.getenv('WATSONX_API_KEY')
        self.project_id = os.getenv('WATSONX_PROJECT_ID')
        self.base_url = os.getenv('WATSONX_URL', 'https://us-south.ml.cloud.ibm.com/ml/v1/text/generation?version=2024-10-01')
        self.model_id = "mistralai/mixtral-8x7b-instruct-v01"
        
        if not self.api_key or not self.project_id:
            logger.warning("Watsonx API credentials not found in environment variables")
    
    def _get_headers(self) -> Dict[str, str]:
        """Get headers for API requests."""
        return {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
    
    def _format_prompt(self, context: str, question: str) -> str:
        """
        Format prompt for Watsonx API.
        
        Args:
            context: Retrieved context from PDFs
            question: User's question
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""You are a helpful AI assistant that answers questions based on the provided context from uploaded documents. 

Instructions:
- Answer the question using ONLY the information provided in the context below
- If the answer is not found in the context, respond with: "I can't find this information in the uploaded documents."
- Keep your answer concise (maximum 200 words)
- Always cite which source(s) you used for your answer
- Be factual and avoid speculation

Context from uploaded documents:
{context}

Question: {question}

Answer:"""
        
        return prompt
    
    def _generate_fallback_response(self, context: str, question: str) -> Dict:
        """
        Generate a fallback response when Watsonx API is not available.
        
        Args:
            context: Retrieved context from PDFs
            question: User's question
            
        Returns:
            Dictionary with fallback response data
        """
        if not context or context == "No relevant information found in the uploaded documents.":
            return {
                'success': True,
                'response': "I can't find this information in the uploaded documents. Please try rephrasing your question or check if the relevant content is in the uploaded PDFs.",
                'full_response': "Fallback response: No relevant context found.",
                'model_used': 'fallback-system'
            }
        
        # Extract key information from context
        context_sentences = context.split('\n')
        relevant_sentences = []
        
        # Find sentences that might be relevant to the question
        question_words = set(question.lower().split())
        
        for sentence in context_sentences:
            if sentence.strip() and not sentence.startswith('[Source'):
                sentence_words = set(sentence.lower().split())
                # Check for word overlap
                if len(question_words.intersection(sentence_words)) > 0:
                    relevant_sentences.append(sentence.strip())
        
        if relevant_sentences:
            # Create a simple response based on relevant sentences
            response = f"Based on the uploaded documents, here's what I found:\n\n"
            for i, sentence in enumerate(relevant_sentences[:3], 1):  # Limit to 3 sentences
                response += f"{i}. {sentence}\n\n"
            response += "Note: This is a basic response. For more detailed AI-powered answers, please configure the Watsonx API credentials in the .env file."
        else:
            response = "I found some relevant content in the uploaded documents, but I need the Watsonx API to provide a proper answer. Please configure your API credentials in the .env file for full AI-powered responses."
        
        return {
            'success': True,
            'response': response,
            'full_response': f"Fallback response for: {question}",
            'model_used': 'fallback-system'
        }
    
    def generate_response(self, context: str, question: str, max_tokens: int = 200) -> Dict:
        """
        Generate response using Watsonx API.
        
        Args:
            context: Retrieved context from PDFs
            question: User's question
            max_tokens: Maximum tokens for response
            
        Returns:
            Dictionary with response data
        """
        if not self.api_key or not self.project_id:
            # Provide a better fallback response when API is not configured
            return self._generate_fallback_response(context, question)
        
        try:
            # Format prompt
            prompt = self._format_prompt(context, question)
            
            # Prepare request payload
            payload = {
                "model_id": self.model_id,
                "input": prompt,
                "parameters": {
                    "decoding_method": "greedy",
                    "max_new_tokens": max_tokens,
                    "min_new_tokens": 10,
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "repetition_penalty": 1.0
                },
                "project_id": self.project_id
            }
            
            logger.info(f"Sending request to Watsonx API for question: {question[:50]}...")
            
            # Make API request
            response = requests.post(
                self.base_url,
                headers=self._get_headers(),
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                
                if 'results' in result and len(result['results']) > 0:
                    generated_text = result['results'][0].get('generated_text', '')
                    
                    # Extract just the answer part (after "Answer:")
                    if 'Answer:' in generated_text:
                        answer = generated_text.split('Answer:')[-1].strip()
                    else:
                        answer = generated_text.strip()
                    
                    logger.info("Successfully generated response from Watsonx")
                    
                    return {
                        'success': True,
                        'response': answer,
                        'full_response': generated_text,
                        'model_used': self.model_id
                    }
                else:
                    logger.error("No results in Watsonx API response")
                    return {
                        'success': False,
                        'error': 'No results in API response',
                        'response': "I can't find this information in the uploaded documents."
                    }
            else:
                logger.error(f"Watsonx API error: {response.status_code} - {response.text}")
                # Use fallback response for API errors
                return self._generate_fallback_response(context, question)
                
        except requests.exceptions.Timeout:
            logger.error("Watsonx API request timed out")
            return self._generate_fallback_response(context, question)
        except requests.exceptions.RequestException as e:
            logger.error(f"Watsonx API request failed: {str(e)}")
            return self._generate_fallback_response(context, question)
        except Exception as e:
            logger.error(f"Unexpected error in Watsonx API call: {str(e)}")
            return self._generate_fallback_response(context, question)

class LLMManager:
    """Manages LLM interactions and response processing."""
    
    def __init__(self):
        """Initialize LLM manager."""
        self.client = WatsonxClient()
        self.conversation_history = []
    
    def process_question(self, context: str, question: str, referenced_chunks: List[Dict]) -> Dict:
        """
        Process a question and return formatted response.
        
        Args:
            context: Retrieved context from PDFs
            question: User's question
            referenced_chunks: List of referenced chunks for display
            
        Returns:
            Dictionary with complete response data
        """
        try:
            # Generate response from LLM
            llm_response = self.client.generate_response(context, question)
            
            # Format response
            response_data = {
                'question': question,
                'answer': llm_response.get('response', ''),
                'referenced_chunks': referenced_chunks,
                'success': llm_response.get('success', False),
                'error': llm_response.get('error', ''),
                'model_used': llm_response.get('model_used', ''),
                'timestamp': self._get_timestamp()
            }
            
            # Add to conversation history
            self.conversation_history.append(response_data)
            
            return response_data
            
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            return {
                'question': question,
                'answer': "I can't find this information in the uploaded documents.",
                'referenced_chunks': referenced_chunks,
                'success': False,
                'error': str(e),
                'model_used': '',
                'timestamp': self._get_timestamp()
            }
    
    def get_conversation_history(self) -> List[Dict]:
        """Get the conversation history."""
        return self.conversation_history
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def export_history_as_text(self) -> str:
        """
        Export conversation history as formatted text.
        
        Returns:
            Formatted text string
        """
        if not self.conversation_history:
            return "No conversation history available."
        
        text_lines = ["StudyMate - Q&A Session History", "=" * 50, ""]
        
        for i, entry in enumerate(self.conversation_history, 1):
            text_lines.append(f"Q{i}: {entry['question']}")
            text_lines.append(f"A{i}: {entry['answer']}")
            
            if entry.get('referenced_chunks'):
                text_lines.append("Referenced Sources:")
                for chunk in entry['referenced_chunks']:
                    text_lines.append(f"  - {chunk['filename']} (Score: {chunk['similarity_score']})")
            
            text_lines.append(f"Timestamp: {entry['timestamp']}")
            text_lines.append("-" * 30)
            text_lines.append("")
        
        return "\n".join(text_lines)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp string."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def create_llm_manager() -> LLMManager:
    """
    Create and return an LLM manager instance.
    
    Returns:
        Initialized LLMManager instance
    """
    return LLMManager()
