
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    mean_squared_error
)


def validate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    task_type="classification"
):
    """
    Analyze model performance on training and testing data.
    """

    if task_type not in ("classification", "regression"):
        raise ValueError(
            "task_type must be classification or regression"
        )

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    if task_type == "classification":
        train_score = accuracy_score(y_train, train_predictions)
        test_score = accuracy_score(y_test, test_predictions)

        train_f1 = f1_score(
            y_train, train_predictions,
            average="weighted",
            zero_division=0
        )

        test_f1 = f1_score(
            y_test, test_predictions,
            average="weighted",
            zero_division=0
        )

        score_name = "accuracy"

        train_metrics = {
            "accuracy": float(train_score),
            "f1_score": float(train_f1)
        }

        test_metrics = {
            "accuracy": float(test_score),
            "f1_score": float(test_f1)
        }

    else:
        train_score = r2_score(y_train, train_predictions)
        test_score = r2_score(y_test, test_predictions)

        train_rmse = np.sqrt(
            mean_squared_error(y_train, train_predictions)
        )

        test_rmse = np.sqrt(
            mean_squared_error(y_test, test_predictions)
        )

        score_name = "r2_score"

        train_metrics = {
            "r2_score": float(train_score),
            "rmse": float(train_rmse)
        }

        test_metrics = {
            "r2_score": float(test_score),
            "rmse": float(test_rmse)
        }

    performance_gap = abs(train_score - test_score)

    if performance_gap > 0.15:
        status = "Possible Overfitting"
    elif train_score < 0.5 and test_score < 0.5:
        status = "Possible Underfitting"
    else:
        status = "Good Generalization"

    return {
        "task_type": task_type,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "performance_gap": float(performance_gap),
        "score_name": score_name,
        "status": status
    }


def compare_train_test_performance(validation_result):
    """
    Return train-test performance comparison.
    """

    return pd.DataFrame([
        {
            "dataset": "Training",
            **validation_result["train_metrics"]
        },
        {
            "dataset": "Testing",
            **validation_result["test_metrics"]
        }
    ])
