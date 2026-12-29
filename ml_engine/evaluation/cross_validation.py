from sklearn.model_selection import cross_validate


def perform_cross_validation(
    model,
    X,
    y,
    cv=5,
    scoring=None,
    task_type="classification",
):
    """Evaluate a model with task-appropriate cross-validation metrics."""
    if scoring is None:
        if task_type == "classification":
            scoring_map = {
                "accuracy": "accuracy",
                "precision": "precision_weighted",
                "recall": "recall_weighted",
                "f1_score": "f1_weighted",
            }
        elif task_type == "regression":
            scoring_map = {
                "mae": "neg_mean_absolute_error",
                "mse": "neg_mean_squared_error",
                "rmse": "neg_root_mean_squared_error",
                "r2_score": "r2",
            }
        else:
            raise ValueError("Task type must be classification or regression.")
    elif isinstance(scoring, str):
        scoring_map = {scoring: scoring}
    elif isinstance(scoring, dict):
        scoring_map = dict(scoring)
    else:
        scoring_map = {metric: metric for metric in scoring}

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring_map,
        return_train_score=False,
    )

    summary = {}
    for metric_name, scorer in scoring_map.items():
        values = results[f"test_{metric_name}"]
        direction = -1 if isinstance(scorer, str) and scorer.startswith("neg_") else 1
        summary[metric_name] = {
            "mean": float(values.mean() * direction),
            "std": float(values.std()),
        }

    return summary
