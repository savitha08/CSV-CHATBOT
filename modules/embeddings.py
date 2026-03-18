"""
Embeddings Manager Module.
Handles FAISS index creation and similarity search.
"""
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Tuple, Optional
from config import EMBEDDING_MODEL, FAISS_TOP_K


class EmbeddingsManager:
    """Manages embeddings and FAISS index for semantic search."""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        """
        Initialize Embeddings Manager.
        
        Args:
            model_name: Name of the sentence transformer model
        """
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.Index] = None
        self.row_texts: List[str] = []
        self.df_reference: Optional[pd.DataFrame] = None
    
    def load_model(self) -> SentenceTransformer:
        """
        Load the sentence transformer model.
        
        Returns:
            Loaded SentenceTransformer model
        """
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model
    
    def row_to_text(self, row: pd.Series, columns: List[str]) -> str:
        """
        Convert a DataFrame row to text representation.
        
        Args:
            row: DataFrame row
            columns: Column names
            
        Returns:
            Text representation of the row
        """
        text_parts = []
        for col in columns:
            value = row[col]
            if pd.notna(value):
                text_parts.append(f"{col}: {value}")
        return " | ".join(text_parts)
    
    def create_index(self, df: pd.DataFrame, progress_callback=None) -> Tuple[faiss.Index, List[str]]:
        """
        Create FAISS index from DataFrame.
        
        Args:
            df: Input DataFrame
            progress_callback: Optional callback for progress updates
            
        Returns:
            Tuple of (FAISS index, row texts)
        """
        self.df_reference = df.copy()
        self.load_model()
        
        # Convert each row to text
        self.row_texts = []
        for idx, row in df.iterrows():
            text = self.row_to_text(row, df.columns.tolist())
            self.row_texts.append(text)
        
        # Create embeddings
        embeddings = self.model.encode(
            self.row_texts, 
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        return self.index, self.row_texts
    
    def search(self, query: str, top_k: int = FAISS_TOP_K) -> Tuple[List[str], List[int], List[float]]:
        """
        Search for similar rows using query.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            Tuple of (matching texts, indices, distances)
        """
        if self.index is None or not self.row_texts:
            return [], [], []
        
        self.load_model()
        
        # Encode query
        query_embedding = self.model.encode([query])
        
        # Search in FAISS index
        distances, indices = self.index.search(
            query_embedding.astype('float32'),
            top_k
        )
        
        # Get relevant texts
        relevant_texts = [self.row_texts[i] for i in indices[0]]
        
        return relevant_texts, indices[0].tolist(), distances[0].tolist()
    
    def get_rows_by_indices(self, indices: List[int]) -> pd.DataFrame:
        """
        Get DataFrame rows by indices.
        
        Args:
            indices: List of row indices
            
        Returns:
            DataFrame with selected rows
        """
        if self.df_reference is None:
            return pd.DataFrame()
        return self.df_reference.iloc[indices]
    
    def is_ready(self) -> bool:
        """
        Check if embeddings are ready for search.
        
        Returns:
            True if index is created and ready
        """
        return self.index is not None and len(self.row_texts) > 0
