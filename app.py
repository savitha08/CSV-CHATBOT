"""
CSV Intelligence Hub - Main Streamlit Application.
A modular app for intelligent CSV querying using Gemini AI.
"""
import streamlit as st
import pandas as pd

# Import configuration
from config import GEMINI_API_KEY, PAGE_TITLE, PAGE_ICON, PAGE_LAYOUT

# Import modules
from modules import (
    GeminiClient,
    CSVCleaner,
    EmbeddingsManager,
    QuestionClassifier,
    StructuredQueryProcessor,
    SemanticQueryProcessor
)

# Import utilities
from utils import SessionStateManager, UIComponents


def configure_page():
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout=PAGE_LAYOUT
    )


def render_sidebar() -> str:
    """Render sidebar and return API key."""
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            value=GEMINI_API_KEY,
            placeholder="Enter your Gemini API key",
            help="Get your API key from https://makersuite.google.com/app/apikey"
        )
        
        if not api_key:
            st.warning("⚠️ Please enter your Gemini API key")
        
        st.divider()
        
        # File upload section
        render_file_upload()
        
        st.divider()
        
        # Status indicators
        UIComponents.display_status_indicators(
            SessionStateManager.has_data(),
            SessionStateManager.is_cleaned(),
            SessionStateManager.has_embeddings()
        )
        
        st.divider()
        
        # Action buttons
        render_action_buttons(api_key)
        
        return api_key


def render_file_upload():
    """Render file upload section."""
    st.header("📁 Upload CSV")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload a CSV file to analyze"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            SessionStateManager.set_raw_df(df)
            st.success(f"✅ Loaded: {len(df)} rows × {len(df.columns)} cols")
        except Exception as e:
            st.error(f"Error loading CSV: {e}")


def render_action_buttons(api_key: str):
    """Render action buttons for data processing."""
    st.header("🔧 Actions")
    
    # Clean CSV button
    if SessionStateManager.has_data():
        if st.button("🧹 Clean CSV", use_container_width=True):
            with st.spinner("Cleaning data..."):
                cleaner = CSVCleaner()
                df_cleaned, stats = cleaner.clean(SessionStateManager.get_raw_df())
                SessionStateManager.set_cleaned_df(df_cleaned)
                SessionStateManager.set_cleaning_stats(stats)
                st.success("✅ CSV Cleaned!")
                st.rerun()
    
    # Create embeddings button
    if SessionStateManager.is_cleaned() and api_key:
        if st.button("🔗 Create Embeddings", use_container_width=True):
            with st.spinner("Creating FAISS embeddings... This may take a moment."):
                embeddings_manager = EmbeddingsManager()
                embeddings_manager.create_index(SessionStateManager.get_cleaned_df())
                SessionStateManager.set_embeddings_manager(embeddings_manager)
                st.success("✅ Embeddings Created!")
                st.rerun()
    
    # Clear data button
    if SessionStateManager.has_data():
        st.divider()
        if st.button("🗑️ Clear All Data", use_container_width=True):
            SessionStateManager.clear_all()
            st.rerun()


def render_data_preview_tab():
    """Render data preview tab."""
    st.subheader("📋 Data Preview")
    
    working_df = SessionStateManager.get_working_df()
    if working_df is not None:
        UIComponents.display_metrics(working_df, SessionStateManager.is_cleaned())
        UIComponents.display_dataframe_preview(working_df)
        
        # Show cleaning stats if available
        stats = SessionStateManager.get_cleaning_stats()
        if stats:
            st.subheader("🧹 Cleaning Summary")
            UIComponents.display_cleaning_stats(stats)


def render_statistics_tab():
    """Render statistics tab."""
    working_df = SessionStateManager.get_working_df()
    if working_df is not None:
        UIComponents.display_statistics(working_df)
        UIComponents.display_column_info(working_df)


def render_chat_tab(api_key: str):
    """Render chat tab for Q&A."""
    st.subheader("💬 Ask Questions About Your Data")
    
    # Check readiness
    if not SessionStateManager.is_cleaned():
        st.warning("⚠️ Please clean the CSV first (sidebar → Clean CSV)")
        return
    
    if not SessionStateManager.has_embeddings():
        st.warning("⚠️ Please create embeddings first (sidebar → Create Embeddings)")
        return
    
    if not api_key:
        st.warning("⚠️ Please enter your Gemini API key")
        return
    
    st.success("✅ Ready to answer questions!")
    
    # Display chat history
    UIComponents.display_chat_history(SessionStateManager.get_chat_history())
    
    # Question input
    question = st.chat_input("Ask a question about your data...")
    
    if question:
        process_question(question, api_key)


def process_question(question: str, api_key: str):
    """Process a user question."""
    # Display user question
    UIComponents.display_chat_message("user", question)
    
    # Process with AI
    with st.chat_message("assistant"):
        with st.spinner("Analyzing your question..."):
            try:
                answer, metadata = execute_query(question, api_key)
                st.write(answer)
                with st.expander("📊 Metadata & Details"):
                    st.json(metadata)
                
                # Save to history
                SessionStateManager.add_to_chat_history(question, answer, metadata)
                
            except Exception as e:
                st.error(f"Error processing question: {e}")


def execute_query(question: str, api_key: str):
    """Execute query based on question type."""
    # Initialize components
    gemini = GeminiClient(api_key)
    embeddings_manager = SessionStateManager.get_embeddings_manager()
    df = SessionStateManager.get_cleaned_df()
    
    # Classify question
    classifier = QuestionClassifier(gemini)
    df_info = {
        'columns': list(df.columns),
        'dtypes': {col: str(df[col].dtype) for col in df.columns}
    }
    question_type = classifier.classify(question, df_info)
    
    # Process based on type
    if question_type == QuestionClassifier.STRUCTURED:
        processor = StructuredQueryProcessor(gemini)
        answer, metadata = processor.process(question, df)
        
        # If structured query fails, fallback to semantic
        if "error" in metadata and metadata.get("error"):
            semantic_processor = SemanticQueryProcessor(gemini, embeddings_manager)
            answer, metadata = semantic_processor.process(question, df)
            metadata["fallback_from"] = "STRUCTURED"
    else:
        processor = SemanticQueryProcessor(gemini, embeddings_manager)
        answer, metadata = processor.process(question, df)
    
    return answer, metadata


def render_main_content(api_key: str):
    """Render main content area."""
    st.title(f"{PAGE_ICON} {PAGE_TITLE}")
    st.markdown("*Powered by Gemini AI - Ask anything about your CSV data!*")
    
    if not SessionStateManager.has_data():
        st.info("👈 Upload a CSV file from the sidebar to get started")
        UIComponents.show_instructions()
        return
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📋 Data Preview", "📊 Statistics", "💬 Chat"])
    
    with tab1:
        render_data_preview_tab()
    
    with tab2:
        render_statistics_tab()
    
    with tab3:
        render_chat_tab(api_key)


def main():
    """Main application entry point."""
    # Configure page
    configure_page()
    
    # Initialize session state
    SessionStateManager.initialize()
    
    # Render sidebar and get API key
    api_key = render_sidebar()
    
    # Render main content
    render_main_content(api_key)


if __name__ == "__main__":
    main()
