
import os
import math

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
from ml_engine.training.persistence import create_model_artifact_path
from ml_engine.training.experiment_tracker import log_experiment
from ml_engine.evaluation.metrics import evaluate_regression
from ml_engine.evaluation.cross_validation import perform_cross_validation
from ml_engine.training.tuning import tune_model


def train_regression_pipeline(
    file_path,
    target_column,
    model_name="Random Forest",
    test_size=0.2,
    random_state=42,
    model_params=None,
    save=True,
    cross_validation_folds=None,
    tuning_grid=None,
    tuning_cv=5,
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
    if len(y) < 3:
        raise ValueError("Regression training needs at least three complete rows.")
    test_rows = math.ceil(len(y) * test_size)
    if test_rows < 2 or len(y) - test_rows < 2:
        raise ValueError(
            "The train/test split needs at least two training rows and two test rows "
            "to calculate R-squared."
        )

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

    cross_validation = None
    if cross_validation_folds is not None:
        folds = int(cross_validation_folds)
        if folds < 2 or folds > len(X_train):
            raise ValueError(
                "Regression cross-validation folds must be between 2 and "
                "the number of training rows."
            )
        cross_validation = perform_cross_validation(
            model,
            X_train,
            y_train,
            cv=folds,
            task_type="regression",
        )

    tuning_results = None
    if tuning_grid:
        tuning_folds = int(tuning_cv)
        if tuning_folds < 2 or tuning_folds > len(X_train):
            raise ValueError(
                "Regression tuning folds must be between 2 and "
                "the number of training rows."
            )
        if not isinstance(tuning_grid, dict) or any(
            not values for values in tuning_grid.values()
        ):
            raise ValueError("Hyperparameter tuning needs non-empty parameter options.")
        tuning_results = tune_model(
            model,
            X_train,
            y_train,
            {
                f"regressor__{parameter}": values
                for parameter, values in tuning_grid.items()
            },
            cv=tuning_folds,
            scoring="neg_root_mean_squared_error",
        )
        model = tuning_results["best_model"]
    else:
        model.fit(X_train, y_train)

    # 9. Evaluate model
    predictions = model.predict(X_test)

    metrics = evaluate_regression(
        y_test,
        predictions
    )
    if cross_validation is not None:
        metrics["cross_validation"] = cross_validation

    # 10. Save model
    model_path = None

    if save:
        model_path = create_model_artifact_path(model_name, "regression")
        save_model(model, model_path)

    parameters = {
        **model_params,
        "test_size": test_size,
        "random_state": random_state,
    }
    if tuning_results is not None:
        parameters["tuning"] = {
            "best_params": tuning_results["best_params"],
            "best_score": float(tuning_results["best_score"]),
            "cv_folds": int(tuning_cv),
        }

    experiment = log_experiment(
        model_name=model_name,
        model_type="regression",
        parameters=parameters,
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
        "experiment": experiment,
        "cross_validation": cross_validation,
        "tuning": tuning_results,
    }
