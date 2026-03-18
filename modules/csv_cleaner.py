"""
CSV Cleaner Module.
Handles cleaning of CSV data - removing duplicates and handling null values.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple


class CSVCleaner:
    """Handles CSV data cleaning operations."""
    
    def __init__(self):
        """Initialize CSV Cleaner."""
        pass
    
    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Clean CSV by removing duplicates and handling null values.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (cleaned DataFrame, cleaning statistics)
        """
        original_rows = len(df)
        original_nulls = df.isnull().sum().sum()
        
        # Remove duplicate rows
        df_cleaned = df.drop_duplicates()
        duplicates_removed = original_rows - len(df_cleaned)
        
        # Handle null values
        df_cleaned = self._handle_nulls(df_cleaned)
        
        nulls_handled = original_nulls - df_cleaned.isnull().sum().sum()
        
        cleaning_stats = {
            "original_rows": original_rows,
            "cleaned_rows": len(df_cleaned),
            "duplicates_removed": duplicates_removed,
            "nulls_handled": int(nulls_handled),
            "columns": list(df_cleaned.columns),
            "column_types": {col: str(df_cleaned[col].dtype) for col in df_cleaned.columns}
        }
        
        return df_cleaned, cleaning_stats
    
    def _handle_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle null values in DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with nulls handled
        """
        df = df.copy()
        
        # For numeric columns, fill with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        
        # For categorical/string columns, fill with mode or 'Unknown'
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()
                if mode_val.empty:
                    df[col] = df[col].fillna('Unknown')
                else:
                    df[col] = df[col].fillna(mode_val[0])
        
        return df
    
    def get_dataframe_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get detailed information about a DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with DataFrame information
        """
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "column_types": {col: str(df[col].dtype) for col in df.columns},
            "null_counts": df.isnull().sum().to_dict(),
            "memory_usage": df.memory_usage(deep=True).sum()
        }
