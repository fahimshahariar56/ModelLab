from ml_engine.dataset.dataset import (
    load_dataset,
    validate_dataset,
    detect_missing_values,
    remove_duplicates
)

from ml_engine.dataset.split import split_dataset


def prepare_dataset(file_path, target_column):

    # 1. Load dataset
    df = load_dataset(file_path)

    # 2. Validate dataset
    validate_dataset(df)

    # 3. Remove duplicates
    df = remove_duplicates(df)

    # 4. Separate X and y
    missing_values = detect_missing_values(df)
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found")
    
    
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # 5. Split dataset
    x_train, x_test, y_train, y_test = split_dataset(X, y)

    # 6. Return results
    return {
    "X_train": x_train,
    "X_test": x_test,
    "y_train": y_train,
    "y_test": y_test,
    "total_samples": len(df),
    "total_features": X.shape[1]
    }
