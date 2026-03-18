# CSV Intelligence Hub 📊

A **modular** Streamlit application that uses Google's Gemini AI to intelligently query CSV files using both structured (pandas) and semantic (RAG/FAISS) approaches.

## Features

- **CSV Upload & Cleaning**: Automatically removes duplicates and handles null values
- **FAISS Embeddings**: Creates vector embeddings for semantic search
- **Dual Query System**:
  - **Structured Queries**: For precise data retrieval using auto-generated pandas code
  - **Semantic Queries**: For context-based questions using RAG (Retrieval Augmented Generation)
- **AI-Powered Responses**: Natural language answers with metadata
- **Modular Architecture**: Easy to modify and extend individual components

## Installation

1. Navigate to the project directory:
```bash
cd /home/umash/hers2
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up your Gemini API key:
   - Edit `.env` file
   - Replace `your_gemini_api_key_here` with your actual Gemini API key
   - Get your key from: https://makersuite.google.com/app/apikey

## Usage

1. Run the Streamlit app:
```bash
streamlit run app.py
```

2. In the app:
   - Enter your Gemini API key in the sidebar (if not set in `.env`)
   - Upload a CSV file
   - Click "Clean CSV" to preprocess the data
   - Click "Create Embeddings" for semantic search capabilities
   - Start asking questions in the Chat tab!

## Question Types

### Type 1: Structured Questions
Questions that require precise data retrieval, filtering, or calculations.

Examples:
- "How many employees are there?"
- "What is the total sales in January?"
- "List all products with price > 100"
- "What is the average age?"
- "Show top 5 customers by revenue"

### Type 2: Semantic Questions
Questions that require understanding context, descriptions, or finding items based on meaning.

Examples:
- "Which book is best about elephants?"
- "Find employees who mentioned food issues in their feedback"
- "What products have descriptions related to outdoor activities?"
- "Which reviews mention quality problems?"

## Modular Architecture

```
hers2/
├── app.py                      # Main Streamlit application
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (API key)
├── .env.example                # Example environment file
├── README.md                   # This file
│
├── modules/                    # Core processing modules
│   ├── __init__.py
│   ├── gemini_client.py        # Gemini API wrapper
│   ├── csv_cleaner.py          # CSV cleaning logic
│   ├── embeddings.py           # FAISS embeddings manager
│   ├── question_classifier.py  # Question type classification
│   ├── structured_query.py     # Pandas query processor
│   └── semantic_query.py       # RAG-based query processor
│
└── utils/                      # Utility modules
    ├── __init__.py
    ├── session_state.py        # Streamlit session management
    └── ui_components.py        # Reusable UI components
```

## Module Descriptions

### `config.py`
Central configuration for API keys, model names, and app settings.

### `modules/gemini_client.py`
Wrapper for Google Gemini API with retry logic.

### `modules/csv_cleaner.py`
Handles CSV cleaning:
- Remove duplicates
- Fill numeric nulls with median
- Fill categorical nulls with mode/'Unknown'

### `modules/embeddings.py`
Manages FAISS index:
- Load sentence transformer model
- Convert rows to text
- Create and search FAISS index

### `modules/question_classifier.py`
Uses Gemini to classify questions as STRUCTURED or SEMANTIC.

### `modules/structured_query.py`
Handles structured queries:
- Generate pandas code from natural language
- Execute in sandbox
- Humanize results

### `modules/semantic_query.py`
Handles semantic queries:
- Search FAISS for relevant rows
- Generate context-aware responses

### `utils/session_state.py`
Manages Streamlit session state for data persistence.

### `utils/ui_components.py`
Reusable UI components for consistent interface.

## How It Works

1. **CSV Cleaning** (`csv_cleaner.py`):
   - Removes duplicate rows
   - Fills numeric nulls with median values
   - Fills categorical nulls with mode or 'Unknown'

2. **FAISS Indexing** (`embeddings.py`):
   - Converts each row to text representation
   - Creates embeddings using sentence-transformers
   - Builds FAISS index for fast similarity search

3. **Question Classification** (`question_classifier.py`):
   - Gemini AI classifies questions as STRUCTURED or SEMANTIC
   - Routes to appropriate processing pipeline

4. **Structured Query Processing** (`structured_query.py`):
   - Generates pandas code based on question
   - Executes in sandboxed environment
   - Humanizes results with natural language

5. **Semantic Query Processing** (`semantic_query.py`):
   - Searches FAISS index for relevant rows
   - Provides context to Gemini AI
   - Generates contextual response

## Response Format

Each response includes:
- **Human-readable answer**: Natural language explanation
- **Metadata JSON**:
  - Query type (STRUCTURED/SEMANTIC)
  - For structured: pandas code used, result shape, data
  - For semantic: relevant indices, retrieved data, similarity results

## Customization

### Change Embedding Model
Edit `config.py`:
```python
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Change to any sentence-transformer model
```

### Change Gemini Model
Edit `config.py`:
```python
GEMINI_MODEL = "gemini-1.5-flash"  # Change to other Gemini models
```

### Modify Cleaning Logic
Edit `modules/csv_cleaner.py` - modify `_handle_nulls()` method.

### Customize UI
Edit `utils/ui_components.py` - add or modify UI components.

### Add New Query Types
1. Create new processor in `modules/`
2. Update `question_classifier.py` to detect new type
3. Update `app.py` to route to new processor

## Requirements

- Python 3.8+
- Gemini API key
- See `requirements.txt` for package dependencies

## Tips

- For best results, ensure your CSV has descriptive column names
- Clean your data before creating embeddings for better semantic search
- Structured queries work best for numerical analysis
- Semantic queries work best for text-heavy columns (descriptions, feedback, etc.)

## License

MIT License
