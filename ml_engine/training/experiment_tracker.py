
import json
import os
import uuid
from datetime import datetime, timezone


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
EXPERIMENT_DIR = os.path.join(PROJECT_ROOT, "artifacts", "experiments")
EXPERIMENT_FILE = os.path.join(EXPERIMENT_DIR, "experiments.json")
LEGACY_EXPERIMENT_FILE = os.path.join(
    PROJECT_ROOT,
    "frontend",
    "artifacts",
    "experiments",
    "experiments.json",
)


def _load_experiments():
    experiment_file = EXPERIMENT_FILE
    if not os.path.exists(experiment_file):
        experiment_file = LEGACY_EXPERIMENT_FILE

    if not os.path.exists(experiment_file):
        return []

    if os.path.getsize(experiment_file) == 0:
        return []

    with open(experiment_file, "r", encoding="utf-8") as file:
        experiments = json.load(file)
    if not isinstance(experiments, list):
        raise ValueError("Experiment history must contain a JSON list.")
    return experiments


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _save_experiments(experiments):
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)

    temp_file = EXPERIMENT_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(
            experiments,
            file,
            indent=4,
            default=_json_default,
            allow_nan=False,
        )

    os.replace(temp_file, EXPERIMENT_FILE)


def log_experiment(
    model_name,
    model_type,
    parameters,
    metrics,
    dataset_name=None,
    model_path=None
):
    experiments = _load_experiments()

    experiment = {
        "experiment_id": str(uuid.uuid4()),
        "model_name": model_name,
        "model_type": model_type,
        "dataset_name": dataset_name,
        "parameters": parameters,
        "metrics": metrics,
        "model_path": model_path,
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    experiments.append(experiment)

    _save_experiments(experiments)

    return experiment


def get_experiments():
    return _load_experiments()


def get_experiment(experiment_id):
    experiments = _load_experiments()

    for experiment in experiments:
        if experiment["experiment_id"] == experiment_id:
            return experiment

    return None


def delete_experiment(experiment_id):
    experiments = _load_experiments()

    updated_experiments = [
        experiment
        for experiment in experiments
        if experiment["experiment_id"] != experiment_id
    ]

    if len(updated_experiments) == len(experiments):
        return False

    _save_experiments(updated_experiments)

    return True


def update_experiment_model_path(experiment_id, model_path):
    """Update an experiment's artifact reference without removing its metrics."""
    experiments = _load_experiments()
    for experiment in experiments:
        if experiment.get("experiment_id") == experiment_id:
            experiment["model_path"] = model_path
            _save_experiments(experiments)
            return True
    return False


def update_experiment(experiment_id, **updates):
    """Update persisted metadata for an existing tracked experiment."""
    allowed_fields = {
        "model_name",
        "model_type",
        "dataset_name",
        "parameters",
        "metrics",
        "model_path",
    }
    invalid_fields = set(updates) - allowed_fields
    if invalid_fields:
        raise ValueError(f"Unsupported experiment fields: {sorted(invalid_fields)}")

    experiments = _load_experiments()
    for experiment in experiments:
        if experiment.get("experiment_id") == experiment_id:
            experiment.update(updates)
            _save_experiments(experiments)
            return True
    return False


def clear_experiments():
    _save_experiments([])


def get_experiment_summary():
    experiments = _load_experiments()

    return {
        "total_experiments": len(experiments),
        "model_names": list({
            experiment["model_name"]
            for experiment in experiments
        }),
        "model_types": list({
            experiment["model_type"]
            for experiment in experiments
        })
    }
