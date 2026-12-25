import pandas as pd 

def load_dataset(file_path):
    """
    Load a CSV dataset and return a pandas DataFrame.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load dataset from {file_path}: {e}")
    
    
    
def validate_dataset(df):

    if df.empty:
        raise ValueError("Dataset is empty")

    if len(df.columns) == 0:
        raise ValueError("Dataset has no columns")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found")

    return True