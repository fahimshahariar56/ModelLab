import pandas as pd
import numpy as np


def get_feature_importance(model, feature_names):
    """
    Extract feature importance from a trained model.
    """

    # Handle sklearn Pipeline
    if hasattr(model, "named_steps"):
        estimator = model.steps[-1][1]
        preprocessor = model.named_steps.get("preprocessor")

        if preprocessor is not None:
            feature_names = preprocessor.get_feature_names_out()

    else:
        estimator = model

    # Tree-based models
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_

    # Linear models
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_).mean(axis=0)

    else:
        raise ValueError(
            "This model does not support feature importance extraction"
        )

    if len(importances) != len(feature_names):
        raise ValueError("Feature names and importance values do not match")

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    return importance_df.sort_values(
        by="importance",
        ascending=False
    ).reset_index(drop=True)
