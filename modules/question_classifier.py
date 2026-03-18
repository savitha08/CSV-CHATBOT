"""
Question Classifier Module.
Classifies questions as STRUCTURED or SEMANTIC.
"""
from typing import Dict, Any
from .gemini_client import GeminiClient


class QuestionClassifier:
    """Classifies questions into structured or semantic types."""
    
    STRUCTURED = "STRUCTURED"
    SEMANTIC = "SEMANTIC"
    
    def __init__(self, gemini_client: GeminiClient):
        """
        Initialize Question Classifier.
        
        Args:
            gemini_client: Gemini API client
        """
        self.gemini = gemini_client
    
    def classify(self, question: str, df_info: Dict[str, Any]) -> str:
        """
        Classify a question as STRUCTURED or SEMANTIC.
        
        Args:
            question: User question
            df_info: DataFrame information (columns, dtypes)
            
        Returns:
            Classification: "STRUCTURED" or "SEMANTIC"
        """
        prompt = self._build_classification_prompt(question, df_info)
        
        try:
            response = self.gemini.generate(prompt)
            return self._parse_classification(response)
        except Exception:
            # Default to structured on error
            return self.STRUCTURED
    
    def _build_classification_prompt(self, question: str, df_info: Dict[str, Any]) -> str:
        """Build the classification prompt."""
        return f"""You are a question classifier for a CSV data analysis system.

Given a question about a CSV dataset, classify it into one of two types:

TYPE 1 - STRUCTURED: Questions that require precise data retrieval, filtering, aggregation, or calculations from the CSV.
Examples:
- "How many employees are there?"
- "What is the total sales in January?"
- "List all products with price > 100"
- "What is the average age?"
- "Show top 5 customers by revenue"
- "Count of items by category"
- "Maximum value in column X"

TYPE 2 - SEMANTIC: Questions that require understanding context, descriptions, finding items based on meaning, or qualitative analysis.
Examples:
- "Which book is best about elephants?"
- "Find employees who mentioned food issues in their feedback"
- "What products have descriptions related to outdoor activities?"
- "Which reviews mention quality problems?"
- "Find similar items to X"
- "What feedback talks about delivery delays?"

Dataset Info:
Columns: {df_info.get('columns', [])}
Sample Data Types: {df_info.get('dtypes', {})}

Question: {question}

Respond with ONLY one word: either "STRUCTURED" or "SEMANTIC"
"""
    
    def _parse_classification(self, response: str) -> str:
        """Parse classification from response."""
        response_upper = response.upper().strip()
        
        if "STRUCTURED" in response_upper:
            return self.STRUCTURED
        elif "SEMANTIC" in response_upper:
            return self.SEMANTIC
        else:
            # Default to structured for ambiguous cases
            return self.STRUCTURED
