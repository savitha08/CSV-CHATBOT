"""
UI Components Module.
Reusable Streamlit UI components.
"""
import streamlit as st
import pandas as pd
from typing import Dict, Any, List


class UIComponents:
    """Reusable UI components for the app."""
    
    @staticmethod
    def display_metrics(df: pd.DataFrame, is_cleaned: bool = False):
        """Display DataFrame metrics."""
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", len(df))
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            status = "✅ Cleaned" if is_cleaned else "⚠️ Raw"
            st.metric("Status", status)
    
    @staticmethod
    def display_dataframe_preview(df: pd.DataFrame, rows: int = 20):
        """Display DataFrame preview."""
        st.dataframe(df.head(rows), use_container_width=True)
    
    @staticmethod
    def display_statistics(df: pd.DataFrame):
        """Display DataFrame statistics."""
        st.subheader("📈 Data Statistics")
        st.dataframe(df.describe(), use_container_width=True)
    
    @staticmethod
    def display_column_info(df: pd.DataFrame):
        """Display column information."""
        st.subheader("📋 Column Information")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Type': [str(df[col].dtype) for col in df.columns],
            'Non-Null Count': [df[col].notna().sum() for col in df.columns],
            'Null Count': [df[col].isna().sum() for col in df.columns],
            'Unique Values': [df[col].nunique() for col in df.columns]
        })
        st.dataframe(col_info, use_container_width=True)
    
    @staticmethod
    def display_cleaning_stats(stats: Dict[str, Any]):
        """Display cleaning statistics."""
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Original Rows", stats.get('original_rows', 0))
        with col2:
            st.metric("Cleaned Rows", stats.get('cleaned_rows', 0))
        with col3:
            st.metric("Duplicates Removed", stats.get('duplicates_removed', 0))
        with col4:
            st.metric("Nulls Handled", stats.get('nulls_handled', 0))
    
    @staticmethod
    def display_chat_message(role: str, content: str, metadata: Dict[str, Any] = None):
        """Display a chat message."""
        with st.chat_message(role):
            st.write(content)
            if metadata:
                with st.expander("📊 Metadata & Details"):
                    st.json(metadata)
    
    @staticmethod
    def display_chat_history(history: List[Dict[str, Any]]):
        """Display chat history."""
        for chat in history:
            UIComponents.display_chat_message("user", chat["question"])
            UIComponents.display_chat_message("assistant", chat["answer"], chat.get("metadata"))
    
    @staticmethod
    def display_status_indicators(has_data: bool, is_cleaned: bool, has_embeddings: bool):
        """Display status indicators."""
        st.markdown("### Status")
        
        # Data status
        if has_data:
            st.success("✅ CSV Loaded")
        else:
            st.warning("⏳ Upload CSV")
        
        # Cleaning status
        if is_cleaned:
            st.success("✅ Data Cleaned")
        elif has_data:
            st.warning("⏳ Clean Required")
        
        # Embeddings status
        if has_embeddings:
            st.success("✅ Embeddings Ready")
        elif is_cleaned:
            st.warning("⏳ Create Embeddings")
    
    @staticmethod
    def show_instructions():
        """Display usage instructions."""
        st.markdown("""
        ### 🚀 How to Use
        
        1. **Enter your Gemini API key** in the sidebar
        2. **Upload a CSV file** to analyze
        3. **Clean the CSV** to remove duplicates and handle nulls
        4. **Create FAISS embeddings** for semantic search
        5. **Ask questions** in the Chat tab!
        
        ---
        
        ### 📝 Question Types
        
        | Type | Description | Examples |
        |------|-------------|----------|
        | **Structured** | Precise data queries | "How many employees?", "Total sales in Q1", "Average price" |
        | **Semantic** | Context-based search | "Which book is about elephants?", "Find feedback about food issues" |
        
        ---
        
        ### ⚙️ How It Works
        
        - **Structured Questions**: Auto-generates pandas queries, executes them safely, and humanizes results
        - **Semantic Questions**: Uses FAISS embeddings for similarity search, then LLM for natural response
        """)
