"""
Session State Manager Module.
Handles Streamlit session state management.
"""
import streamlit as st
import pandas as pd
from typing import Optional, List, Dict, Any


class SessionStateManager:
    """Manages Streamlit session state."""
    
    # Session state keys
    KEY_DF_RAW = 'df_raw'
    KEY_DF_CLEANED = 'df_cleaned'
    KEY_EMBEDDINGS_MANAGER = 'embeddings_manager'
    KEY_CHAT_HISTORY = 'chat_history'
    KEY_CLEANING_STATS = 'cleaning_stats'
    
    @classmethod
    def initialize(cls):
        """Initialize all session state variables."""
        if cls.KEY_DF_RAW not in st.session_state:
            st.session_state[cls.KEY_DF_RAW] = None
        
        if cls.KEY_DF_CLEANED not in st.session_state:
            st.session_state[cls.KEY_DF_CLEANED] = None
        
        if cls.KEY_EMBEDDINGS_MANAGER not in st.session_state:
            st.session_state[cls.KEY_EMBEDDINGS_MANAGER] = None
        
        if cls.KEY_CHAT_HISTORY not in st.session_state:
            st.session_state[cls.KEY_CHAT_HISTORY] = []
        
        if cls.KEY_CLEANING_STATS not in st.session_state:
            st.session_state[cls.KEY_CLEANING_STATS] = None
    
    # Raw DataFrame
    @classmethod
    def get_raw_df(cls) -> Optional[pd.DataFrame]:
        return st.session_state.get(cls.KEY_DF_RAW)
    
    @classmethod
    def set_raw_df(cls, df: pd.DataFrame):
        st.session_state[cls.KEY_DF_RAW] = df
    
    # Cleaned DataFrame
    @classmethod
    def get_cleaned_df(cls) -> Optional[pd.DataFrame]:
        return st.session_state.get(cls.KEY_DF_CLEANED)
    
    @classmethod
    def set_cleaned_df(cls, df: pd.DataFrame):
        st.session_state[cls.KEY_DF_CLEANED] = df
    
    # Working DataFrame (cleaned if available, else raw)
    @classmethod
    def get_working_df(cls) -> Optional[pd.DataFrame]:
        cleaned = cls.get_cleaned_df()
        if cleaned is not None:
            return cleaned
        return cls.get_raw_df()
    
    # Embeddings Manager
    @classmethod
    def get_embeddings_manager(cls):
        return st.session_state.get(cls.KEY_EMBEDDINGS_MANAGER)
    
    @classmethod
    def set_embeddings_manager(cls, manager):
        st.session_state[cls.KEY_EMBEDDINGS_MANAGER] = manager
    
    # Chat History
    @classmethod
    def get_chat_history(cls) -> List[Dict[str, Any]]:
        return st.session_state.get(cls.KEY_CHAT_HISTORY, [])
    
    @classmethod
    def add_to_chat_history(cls, question: str, answer: str, metadata: Dict[str, Any]):
        history = cls.get_chat_history()
        history.append({
            "question": question,
            "answer": answer,
            "metadata": metadata
        })
        st.session_state[cls.KEY_CHAT_HISTORY] = history
    
    @classmethod
    def clear_chat_history(cls):
        st.session_state[cls.KEY_CHAT_HISTORY] = []
    
    # Cleaning Stats
    @classmethod
    def get_cleaning_stats(cls) -> Optional[Dict[str, Any]]:
        return st.session_state.get(cls.KEY_CLEANING_STATS)
    
    @classmethod
    def set_cleaning_stats(cls, stats: Dict[str, Any]):
        st.session_state[cls.KEY_CLEANING_STATS] = stats
    
    # Clear all data
    @classmethod
    def clear_all(cls):
        """Clear all session state data."""
        st.session_state[cls.KEY_DF_RAW] = None
        st.session_state[cls.KEY_DF_CLEANED] = None
        st.session_state[cls.KEY_EMBEDDINGS_MANAGER] = None
        st.session_state[cls.KEY_CHAT_HISTORY] = []
        st.session_state[cls.KEY_CLEANING_STATS] = None
    
    # Status checks
    @classmethod
    def has_data(cls) -> bool:
        return cls.get_raw_df() is not None
    
    @classmethod
    def is_cleaned(cls) -> bool:
        return cls.get_cleaned_df() is not None
    
    @classmethod
    def has_embeddings(cls) -> bool:
        manager = cls.get_embeddings_manager()
        return manager is not None and manager.is_ready()
    
    @classmethod
    def is_ready_for_questions(cls) -> bool:
        return cls.is_cleaned() and cls.has_embeddings()
