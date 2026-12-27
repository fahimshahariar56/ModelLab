import pandas as pd 


# Load dataset function

def load_dataset(file_path):
    """
    Load a CSV dataset and return a pandas DataFrame.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load dataset from {file_path}: {e}")
    
    
# Dataset validation function
    
def validate_dataset(df):

    if df.empty:
        raise ValueError("Dataset is empty")

    if len(df.columns) == 0:
        raise ValueError("Dataset has no columns")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found")

    return True

#  missing values detection function

def detect_missing_values(df):

    missing_values = df.isnull().sum()

    return missing_values



# Fill missing values function


def fill_missing_values(df, strategy="mean"):

    df = df.copy()

    numerical_columns = df.select_dtypes(include="number").columns

    if strategy == "mean":
        df[numerical_columns] = df[numerical_columns].fillna(
            df[numerical_columns].mean()
        )

    elif strategy == "median":
        df[numerical_columns] = df[numerical_columns].fillna(
            df[numerical_columns].median()
        )

    else:
        raise ValueError("Unsupported strategy")

    return df



# Duplicate detection function

def detect_duplicates(df):
    duplicate_count = df.duplicated().sum()

    return duplicate_count


# Duplicate removal function

def remove_duplicates(df):
    df = df.copy()

    df = df.drop_duplicates()

    return df


# Dataset summary function

def get_dataset_summary(df):
    summary = {
        "num_rows": df.shape[0],
        "num_columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "missing_values": detect_missing_values(df).to_dict(),
        "duplicate_count": detect_duplicates(df),
    }

    return summary