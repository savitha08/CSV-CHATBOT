"""
Structured Query Processor Module.
Handles pandas-based structured queries.
"""
import pandas as pd
import numpy as np
import json
from typing import Dict, Any, Tuple, Optional, Union
from .gemini_client import GeminiClient


class StructuredQueryProcessor:
    """Processes structured questions using pandas queries."""
    
    def __init__(self, gemini_client: GeminiClient):
        """
        Initialize Structured Query Processor.
        
        Args:
            gemini_client: Gemini API client
        """
        self.gemini = gemini_client
    
    def process(self, question: str, df: pd.DataFrame) -> Tuple[str, Dict[str, Any]]:
        """
        Process a structured question.
        
        Args:
            question: User question
            df: DataFrame to query
            
        Returns:
            Tuple of (human response, metadata)
        """
        # Generate pandas query
        code = self.generate_query(question, df)
        
        # Execute query in sandbox
        result, error = self.execute_query(code, df)
        
        if error:
            return f"Query execution failed: {error}", {
                "query_type": "STRUCTURED",
                "error": error,
                "generated_code": code
            }
        
        # Humanize the result
        human_response, metadata = self.humanize_result(question, result, code)
        
        return human_response, metadata
    
    def generate_query(self, question: str, df: pd.DataFrame) -> str:
        """
        Generate pandas query code from question.
        
        Args:
            question: User question
            df: DataFrame for context
            
        Returns:
            Generated Python/pandas code
        """
        prompt = self._build_query_prompt(question, df)
        response = self.gemini.generate(prompt)
        
        # Clean up the code
        code = response.replace("```python", "").replace("```", "").strip()
        
        return code
    
    def _build_query_prompt(self, question: str, df: pd.DataFrame) -> str:
        """Build prompt for query generation."""
        df_head = df.head().to_string()
        sample_rows = df.sample(min(5, len(df))).to_string()
        columns_info = {col: str(df[col].dtype) for col in df.columns}
        
        return f"""You are a pandas expert. Generate a Python pandas query to answer the user's question.

DataFrame Information:
- Columns and Types: {json.dumps(columns_info)}
- First 5 rows:
{df_head}

- 5 Sample rows:
{sample_rows}

User Question: {question}

IMPORTANT RULES:
1. The DataFrame variable is named 'df'
2. Return ONLY the Python code, no explanations
3. The code should result in a DataFrame or Series that answers the question
4. Store the result in a variable called 'result'
5. Do NOT use print() or display()
6. Handle potential errors gracefully
7. If aggregation is needed, use appropriate pandas functions
8. For string matching, use case-insensitive matching with .str.lower()

Example format:
result = df[df['column'] > value].head(10)

OR

result = df.groupby('column')['value'].sum().reset_index()

Generate the pandas code:
"""
    
    def execute_query(self, code: str, df: pd.DataFrame) -> Tuple[Optional[Any], Optional[str]]:
        """
        Execute pandas query in sandboxed environment.
        
        Args:
            code: Python code to execute
            df: DataFrame to query
            
        Returns:
            Tuple of (result, error message)
        """
        # Create restricted namespace
        namespace = {
            'df': df.copy(),
            'pd': pd,
            'np': np,
        }
        
        try:
            exec(code, namespace)
            result = namespace.get('result', None)
            
            if result is None:
                return None, "No result was generated from the query."
            
            return result, None
        except Exception as e:
            return None, str(e)
    
    def humanize_result(
        self, 
        question: str, 
        result: Any, 
        code: str
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Convert query result to human-readable response.
        
        Args:
            question: Original question
            result: Query result
            code: Generated code
            
        Returns:
            Tuple of (human response, metadata)
        """
        # Convert result to string and JSON
        result_str, result_json = self._format_result(result)
        
        # Generate human response
        prompt = self._build_humanize_prompt(question, result_str)
        human_response = self.gemini.generate(prompt)
        
        # Build metadata
        metadata = self._build_metadata(result, code, result_json)
        
        return human_response, metadata
    
    def _format_result(self, result: Any) -> Tuple[str, Any]:
        """Format result for display and JSON."""
        if isinstance(result, pd.DataFrame):
            result_str = result.to_string()
            result_json = result.head(100).to_dict(orient='records')  # Limit size
        elif isinstance(result, pd.Series):
            result_str = result.to_string()
            result_json = result.head(100).to_dict()
        else:
            result_str = str(result)
            result_json = {"value": result}
        
        return result_str, result_json
    
    def _build_humanize_prompt(self, question: str, result_str: str) -> str:
        """Build prompt for humanizing results."""
        return f"""You are a data analyst assistant. Convert the following query result into a clear, human-readable response.

Original Question: {question}

Query Result:
{result_str}

Instructions:
1. Explain the results in natural language
2. Highlight key findings
3. If there are numbers, present them clearly
4. Keep the response concise but informative
5. If the result is empty, explain that no matching data was found

Generate the human-readable response:
"""
    
    def _build_metadata(
        self, 
        result: Any, 
        code: str, 
        result_json: Any
    ) -> Dict[str, Any]:
        """Build metadata dictionary."""
        metadata = {
            "query_type": "STRUCTURED",
            "pandas_code": code,
            "result_shape": None,
            "result_count": None,
            "result_data": None
        }
        
        if hasattr(result, 'shape'):
            metadata["result_shape"] = list(result.shape)
        
        if hasattr(result, '__len__'):
            metadata["result_count"] = len(result)
        
        # Include result data if not too large
        result_json_str = json.dumps(result_json, default=str)
        if len(result_json_str) < 5000:
            metadata["result_data"] = result_json
        else:
            metadata["result_data"] = "Data too large to include in metadata"
        
        return metadata
