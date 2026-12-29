
import os
import json

from ml_engine.training.registry import (
    register_model,
    get_registered_models,
    get_model_info
)


def test_model_registry():

    # 1. Register a model
    register_model(
        model_name="Logistic Regression",
        model_type="Classification",
        metrics={
            "accuracy": 0.92,
            "precision": 1.0,
            "recall": 0.85,
            "f1_score": 0.92
        },
        model_path="artifacts/models/logistic_regression.joblib"
    )

    # 2. Get all registered models
    models = get_registered_models()

    assert len(models) >= 1
    print("Model registration successful!")

    # 3. Get specific model information
    model_info = get_model_info("Logistic Regression")

    assert model_info is not None
    assert model_info["model_name"] == "Logistic Regression"
    assert model_info["model_type"] == "Classification"

    print("Model information retrieved successfully!")

    # 4. Verify metrics
    assert model_info["metrics"]["accuracy"] == 0.92

    print("Metrics verification successful!")

    # 5. Verify duplicate prevention
    register_model(
        model_name="Logistic Regression",
        model_type="Classification",
        metrics={"accuracy": 0.95},
        model_path="artifacts/models/logistic_regression.joblib"
    )

    models = get_registered_models()

    matching_models = [
        model for model in models
        if model["model_name"] == "Logistic Regression"
    ]

    assert len(matching_models) == 1
    assert matching_models[0]["metrics"]["accuracy"] == 0.95

    print("Duplicate prevention successful!")

    # 6. Verify JSON file
    assert os.path.exists("artifacts/models/registry.json")

    with open("artifacts/models/registry.json", "r") as file:
        json.load(file)

    print("JSON file verification successful!")


if __name__ == "__main__":
    test_model_registry()
    print("\nAll registry tests passed!")
