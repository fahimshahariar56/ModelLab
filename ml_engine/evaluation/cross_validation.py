from sklearn.model_selection import cross_validate


def perform_cross_validation(
    model,
    X,
    y,
    cv=5,
    scoring=None
):
    """
    Evaluate a model using cross-validation.
    """

    if scoring is None:
        scoring = [
            "accuracy",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted"
        ]

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    summary = {}

    for metric in scoring:
        summary[metric] = {
            "mean": results[f"test_{metric}"].mean(),
            "std": results[f"test_{metric}"].std()
        }

    return summary
