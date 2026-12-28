import os
import joblib


def save_model(model, file_path):
    """
    Save the trained model to the specified file path.
    """
    directory = os.path.dirname(file_path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    joblib.dump(model, file_path)


def load_model(file_path):
    """
    Load a trained model from the specified file path.
    """
    return joblib.load(file_path)