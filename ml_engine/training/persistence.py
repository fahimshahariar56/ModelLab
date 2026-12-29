import os
import re
import uuid
from pathlib import Path

import joblib


def create_model_artifact_path(model_name, task_type):
    """Create a unique, project-relative path for a trained model artifact."""
    safe_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(model_name).lower().replace(" ", "_"),
    ).strip("_")
    safe_name = safe_name or "model"
    return str(
        Path("artifacts")
        / "models"
        / f"{safe_name}_{task_type}_{uuid.uuid4().hex[:12]}.joblib"
    )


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