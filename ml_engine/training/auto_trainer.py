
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
from ml_engine.training.experiment_tracker import log_experiment


def auto_train(
    X,
    y,
    task_type="classification",
    test_size=0.2,
    random_state=42,
    model_params=None,
    save_best=True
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

        stratify = y

    elif task_type == "regression":
        model_registry = REGRESSION_MODELS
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
        model_path = (
            f"artifacts/models/auto_best_"
            f"{task_type}.joblib"
        )

        save_model(best_model, model_path)

    experiment = log_experiment(
        model_name=best_model_name,
        model_type=task_type,
        parameters={
            "test_size": test_size,
            "random_state": random_state,
            "auto_training": True
        },
        metrics=successful_models[best_model_name]["metrics"],
        model_path=model_path
    )

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_score": successful_models[best_model_name]["score"],
        "results": results,
        "trained_models": trained_models,
        "model_path": model_path,
        "experiment": experiment
    }
