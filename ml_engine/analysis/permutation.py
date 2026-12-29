import pandas as pd
from sklearn.inspection import permutation_importance


def calculate_permutation_importance(
    model,
    X,
    y,
    scoring="accuracy",
    n_repeats=10,
    random_state=42
):
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std
    })

    return importance_df.sort_values(
        by="importance_mean",
        ascending=False
    ).reset_index(drop=True)
