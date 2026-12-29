
import math
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.training.model_selector import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS
)
from ml_engine.evaluation.metrics import (
    evaluate_classification,
    evaluate_regression
)
from ml_engine.training.persistence import save_model
from ml_engine.training.persistence import create_model_artifact_path
from ml_engine.training.experiment_tracker import log_experiment


def auto_train(
    X,
    y,
    task_type="classification",
    test_size=0.2,
    random_state=42,
    model_params=None,
    save_best=True,
    save_all_models=False,
    dataset_name=None,
):
    """
    Automatically train and compare multiple ML models.
    """

    if model_params is None:
        model_params = {}

    if task_type == "classification":
        model_registry = CLASSIFICATION_MODELS

        if y.nunique() < 2:
            raise ValueError("Classification requires at least 2 classes")
        if y.isna().any():
            raise ValueError("Classification target contains missing values.")
        if int(y.value_counts().min()) < 2:
            raise ValueError(
                "Each classification class needs at least two rows for a stratified split."
            )
        class_count = int(y.nunique())
        test_rows = math.ceil(len(y) * test_size)
        if test_rows < class_count or len(y) - test_rows < class_count:
            raise ValueError(
                "The train and test splits must each contain at least one row per class."
            )

        stratify = y

    elif task_type == "regression":
        model_registry = REGRESSION_MODELS
        if y.isna().any():
            raise ValueError("Regression target contains missing values.")
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression target must be numerical.")
        test_rows = math.ceil(len(y) * test_size)
        if test_rows < 2 or len(y) - test_rows < 2:
            raise ValueError(
                "Regression training needs at least two rows in both splits "
                "to calculate R-squared."
            )
        stratify = None

    else:
        raise ValueError(
            "Task type must be classification or regression"
        )

    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not numerical_columns and not categorical_columns:
        raise ValueError("No supported feature columns found")

    unsupported_columns = [
        column for column in X.columns
        if column not in numerical_columns + categorical_columns
    ]

    if unsupported_columns:
        raise ValueError(
            f"Unsupported feature types: {unsupported_columns}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )

    results = {}
    trained_models = {}

    for model_name, model_class in model_registry.items():

        try:
            params = model_params.get(model_name, {})

            estimator = model_class(**params)

            model = Pipeline([
                (
                    "preprocessor",
                    build_preprocessor(
                        numerical_columns,
                        categorical_columns
                    )
                ),
                (
                    "classifier" if task_type == "classification"
                    else "regressor",
                    estimator
                )
            ])

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            if task_type == "classification":
                metrics = evaluate_classification(
                    y_test,
                    predictions
                )
                score = metrics["accuracy"]

            else:
                metrics = evaluate_regression(
                    y_test,
                    predictions
                )
                score = metrics["r2_score"]

            results[model_name] = {
                "metrics": metrics,
                "score": float(score),
                "status": "success"
            }

            trained_models[model_name] = model

        except Exception as error:
            results[model_name] = {
                "metrics": {},
                "score": None,
                "status": "failed",
                "error": str(error)
            }

    successful_models = {
        name: result
        for name, result in results.items()
        if result["status"] == "success"
    }

    if not successful_models:
        raise RuntimeError("All model training attempts failed")

    best_model_name = max(
        successful_models,
        key=lambda name: successful_models[name]["score"]
    )

    best_model = trained_models[best_model_name]

    model_path = None

    if save_best:
        if save_all_models:
            model_path = None
        else:
            model_path = create_model_artifact_path(
                f"auto_best_{best_model_name}",
                task_type,
            )
            save_model(best_model, model_path)

    experiments = []
    if save_all_models:
        for model_name, model in trained_models.items():
            artifact_path = None
            try:
                artifact_path = create_model_artifact_path(
                    model_name,
                    task_type,
                )
                save_model(model, artifact_path)
                experiment = log_experiment(
                    model_name=model_name,
                    model_type=task_type,
                    parameters={
                        "test_size": test_size,
                        "random_state": random_state,
                        "auto_training": True,
                        **model_params.get(model_name, {}),
                    },
                    metrics=results[model_name]["metrics"],
                    dataset_name=dataset_name,
                    model_path=artifact_path,
                )
                results[model_name]["model_path"] = artifact_path
                results[model_name]["experiment"] = experiment
                experiments.append(experiment)
            except (OSError, TypeError, ValueError) as error:
                if artifact_path and Path(artifact_path).is_file():
                    Path(artifact_path).unlink()
                results[model_name]["persistence_error"] = str(error)

        model_path = results.get(best_model_name, {}).get("model_path")
        experiment = results.get(best_model_name, {}).get("experiment")
    else:
        experiment = log_experiment(
            model_name=best_model_name,
            model_type=task_type,
            parameters={
                "test_size": test_size,
                "random_state": random_state,
                "auto_training": True,
                **model_params.get(best_model_name, {}),
            },
            metrics=successful_models[best_model_name]["metrics"],
            dataset_name=dataset_name,
            model_path=model_path,
        )
        experiments.append(experiment)

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_score": successful_models[best_model_name]["score"],
        "results": results,
        "trained_models": trained_models,
        "model_path": model_path,
        "experiment": experiment,
        "experiments": experiments,
    }
