"""
Semantic Query Processor Module.
Handles RAG-based semantic queries using FAISS.
"""
import pandas as pd
from typing import Dict, Any, Tuple, List
from .gemini_client import GeminiClient
from .embeddings import EmbeddingsManager


class SemanticQueryProcessor:
    """Processes semantic questions using RAG."""
    
    def __init__(self, gemini_client: GeminiClient, embeddings_manager: EmbeddingsManager):
        """
        Initialize Semantic Query Processor.
        
        Args:
            gemini_client: Gemini API client
            embeddings_manager: Embeddings manager for FAISS search
        """
        self.gemini = gemini_client
        self.embeddings = embeddings_manager
    
    def process(self, question: str, df: pd.DataFrame, top_k: int = 5) -> Tuple[str, Dict[str, Any]]:
        """
        Process a semantic question using RAG.
        
        Args:
            question: User question
            df: DataFrame (for reference)
            top_k: Number of similar results to retrieve
            
        Returns:
            Tuple of (human response, metadata)
        """
        # Check if embeddings are ready
        if not self.embeddings.is_ready():
            return "Embeddings not ready. Please create FAISS index first.", {
                "query_type": "SEMANTIC",
                "error": "FAISS index not created"
            }
        
        # Perform semantic search
        relevant_texts, indices, distances = self.embeddings.search(question, top_k)
        
        if not relevant_texts:
            return "No relevant data found.", {
                "query_type": "SEMANTIC",
                "error": "No matching results"
            }
        
        # Get actual rows from DataFrame
        relevant_rows = self.embeddings.get_rows_by_indices(indices)
        relevant_rows_dict = relevant_rows.to_dict(orient='records')
        
        # Generate response using LLM
        human_response = self._generate_response(question, relevant_texts)
        
        # Build metadata
        metadata = self._build_metadata(indices, distances, relevant_rows_dict, relevant_texts)
        
        return human_response, metadata
    
    def _generate_response(self, question: str, relevant_texts: List[str]) -> str:
        """
        Generate response from relevant context.
        
        Args:
            question: User question
            relevant_texts: Retrieved relevant texts
            
        Returns:
            Generated response
        """
        context = self._format_context(relevant_texts)
        prompt = self._build_response_prompt(question, context)
        
        return self.gemini.generate(prompt)
    
    def _format_context(self, relevant_texts: List[str]) -> str:
        """Format retrieved texts as context."""
        return "\n".join([
            f"Row {i+1}: {text}" 
            for i, text in enumerate(relevant_texts)
        ])
    
    def _build_response_prompt(self, question: str, context: str) -> str:
        """Build prompt for response generation."""
        return f"""You are a helpful data analyst. Answer the user's question based on the relevant data retrieved from the CSV file.

User Question: {question}

Relevant Data from CSV:
{context}

Instructions:
1. Answer the question based ONLY on the provided data
2. Be specific and cite relevant information from the data
3. If the data doesn't contain enough information to fully answer, acknowledge this
4. Provide a clear, helpful response
5. If multiple items match, list them with key details

Generate your response:
"""
    
    def _build_metadata(
        self, 
        indices: List[int], 
        distances: List[float],
        relevant_rows: List[Dict],
        relevant_texts: List[str]
    ) -> Dict[str, Any]:
        """Build metadata dictionary."""
        return {
            "query_type": "SEMANTIC",
            "retrieval_method": "FAISS_L2",
            "results_count": len(indices),
            "row_indices": indices,
            "similarity_distances": [round(d, 4) for d in distances],
            "retrieved_data": relevant_rows if len(str(relevant_rows)) < 5000 else "Data too large",
            "context_snippets": relevant_texts[:3]  # First 3 for brevity
        }
