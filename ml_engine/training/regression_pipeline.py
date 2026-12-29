
import os
import re

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from ml_engine.dataset.dataset import (
    load_dataset,
    validate_dataset,
    remove_duplicates
)

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.training.model_selector import create_model
from ml_engine.training.persistence import save_model
from ml_engine.training.experiment_tracker import log_experiment
from ml_engine.evaluation.metrics import evaluate_regression


def train_regression_pipeline(
    file_path,
    target_column,
    model_name="Random Forest",
    test_size=0.2,
    random_state=42,
    model_params=None,
    save=True
):
    """
    Complete regression training pipeline.
    """

    if model_params is None:
        model_params = {}

    # 1. Load dataset
    df = load_dataset(file_path)
    validate_dataset(df)
    df = remove_duplicates(df)

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found"
        )

    # 2. Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    if not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression target must be numerical")

    if y.isna().any():
        raise ValueError("Target column contains missing values")

    # 3. Detect feature types
    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    unsupported_columns = [
        column for column in X.columns
        if column not in numerical_columns + categorical_columns
    ]

    if unsupported_columns:
        raise ValueError(
            f"Unsupported feature types: {unsupported_columns}"
        )

    # 4. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    # 5. Build preprocessing pipeline
    preprocessor = build_preprocessor(
        numerical_columns,
        categorical_columns
    )

    # 6. Create regression model
    estimator = create_model(
        model_name,
        "regression",
        **model_params
    )

    # 7. Complete ML pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", estimator)
    ])

    # 8. Train model
    model.fit(X_train, y_train)

    # 9. Evaluate model
    predictions = model.predict(X_test)

    metrics = evaluate_regression(
        y_test,
        predictions
    )

    # 10. Save model
    model_path = None

    if save:
        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            model_name.lower().replace(" ", "_")
        )

        model_path = os.path.join(
            "artifacts",
            "models",
            f"{safe_name}_regression.joblib"
        )

        save_model(model, model_path)

    # 11. Track experiment
    experiment = log_experiment(
        model_name=model_name,
        model_type="regression",
        parameters={
            **model_params,
            "test_size": test_size,
            "random_state": random_state
        },
        metrics=metrics,
        dataset_name=os.path.basename(file_path),
        model_path=model_path
    )

    return {
        "model": model,
        "metrics": metrics,
        "predictions": predictions,
        "y_test": y_test,
        "model_path": model_path,
        "experiment": experiment
    }
