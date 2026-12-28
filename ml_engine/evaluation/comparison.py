from ml_engine.evaluation.metrics import evaluate_classification


def compare_models(models, X_train, X_test, y_train, y_test):
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = evaluate_classification(y_test, y_pred)

    return results