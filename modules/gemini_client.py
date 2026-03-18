"""
Gemini API Client Module.
Handles all interactions with Google's Gemini AI.
"""
import google.generativeai as genai
from config import GEMINI_MODEL


class GeminiClient:
    """Client for interacting with Gemini AI."""
    
    def __init__(self, api_key: str):
        """
        Initialize Gemini client.
        
        Args:
            api_key: Gemini API key
        """
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(GEMINI_MODEL)
    
    def generate(self, prompt: str) -> str:
        """
        Generate response from Gemini.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated text response
        """
        response = self.model.generate_content(prompt)
        return response.text.strip()
    
    def generate_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """
        Generate response with retry logic.
        
        Args:
            prompt: Input prompt
            max_retries: Maximum number of retries
            
        Returns:
            Generated text response
        """
        last_error = None
        for attempt in range(max_retries):
            try:
                return self.generate(prompt)
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    continue
        raise last_error
