"""
Dataset Loader
"""

from pathlib import Path
import pandas as pd

from .exceptions import DatasetNotFoundError

def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load a dataset from a CSV file.

    Args:
        file_path (str): The path to the CSV file.
    
    Returns:
        pd.DataFrame: The loaded dataset.
    
    Raises:
        DatasetNotFoundError: If the dataset file is not found.
    """

    path = Path(file_path)

    if not path.exists():
        raise DatasetNotFoundError(f"Dataset file not found: {file_path}")
    
    df = pd.read_csv(path) 

    return df