import pandas as pd

from ml_engine.training.persistence import load_model


def predict(model_path, input_data):
    """
    Load a saved model and make predictions.
    """

    model = load_model(model_path)

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    elif not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a dictionary or DataFrame")

    predictions = model.predict(input_data)

    return predictions


def predict_proba(model_path, input_data):
    """
    Return prediction probabilities for classification models.
    """

    model = load_model(model_path)

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    elif not isinstance(input_data, pd.DataFrame):
        raise TypeError("input_data must be a dictionary or DataFrame")

    if not hasattr(model, "predict_proba"):
        raise ValueError("This model does not support predict_proba")

    return model.predict_proba(input_data)
