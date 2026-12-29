from ml_engine.evaluation.metrics import (
    evaluate_classification,
    evaluate_regression,
)


def compare_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test,
    task_type="classification",
):
    """Fit each provided model and compare task-appropriate test metrics."""
    if task_type not in {"classification", "regression"}:
        raise ValueError("Task type must be classification or regression.")

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if task_type == "classification":
            results[name] = evaluate_classification(y_test, y_pred)
        else:
            results[name] = evaluate_regression(y_test, y_pred)

    return results