from sklearn.model_selection import GridSearchCV


def tune_model(model, X, y, param_grid, cv=5, scoring="accuracy"):
    """
    Find the best hyperparameters using GridSearchCV.
    """

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=True
    )

    grid_search.fit(X, y)

    return {
        "best_model": grid_search.best_estimator_,
        "best_params": grid_search.best_params_,
        "best_score": grid_search.best_score_
    }
