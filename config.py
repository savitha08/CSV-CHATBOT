"""
Configuration settings for the CSV Intelligence Hub.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Model Configuration
GEMINI_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# FAISS Configuration
FAISS_TOP_K = 5  # Number of results for semantic search

# Streamlit Configuration
PAGE_TITLE = "CSV Intelligence Hub"
PAGE_ICON = "📊"
PAGE_LAYOUT = "wide"
