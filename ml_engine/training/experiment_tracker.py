
import json
import os
import uuid
from datetime import datetime, timezone


EXPERIMENT_DIR = "artifacts/experiments"
EXPERIMENT_FILE = os.path.join(
    EXPERIMENT_DIR,
    "experiments.json"
)


def _load_experiments():
    if not os.path.exists(EXPERIMENT_FILE):
        return []

    if os.path.getsize(EXPERIMENT_FILE) == 0:
        return []

    with open(EXPERIMENT_FILE, "r") as file:
        return json.load(file)


def _save_experiments(experiments):
    os.makedirs(EXPERIMENT_DIR, exist_ok=True)

    temp_file = EXPERIMENT_FILE + ".tmp"

    with open(temp_file, "w") as file:
        json.dump(experiments, file, indent=4, default=str)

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
