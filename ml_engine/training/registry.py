import json
import os
from datetime import datetime, timezone


REGISTRY_PATH = "artifacts/models/registry.json"


def register_model(model_name, model_type, metrics, model_path):
    """
    Register a trained model in the model registry.
    """

    os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)

    if os.path.exists(REGISTRY_PATH) and os.path.getsize(REGISTRY_PATH) > 0:
        with open(REGISTRY_PATH, "r") as file:
            registry = json.load(file)
    else:
        registry = []

    model_info = {
        "model_name": model_name,
        "model_type": model_type,
        "metrics": metrics,
        "model_path": model_path,
        "registered_at": datetime.now(timezone.utc).isoformat()
    }

    # Update existing model instead of creating duplicates
    for index, model in enumerate(registry):
        if model["model_name"] == model_name:
            registry[index] = model_info
            break
    else:
        registry.append(model_info)

    with open(REGISTRY_PATH, "w") as file:
        json.dump(registry, file, indent=4)


def get_registered_models():
    """
    Return all registered models.
    """

    if not os.path.exists(REGISTRY_PATH):
        return []

    with open(REGISTRY_PATH, "r") as file:
        return json.load(file)


def get_model_info(model_name):
    """
    Return information about a specific registered model.
    """

    registry = get_registered_models()

    for model in registry:
        if model["model_name"] == model_name:
            return model

    return None
