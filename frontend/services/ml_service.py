import hashlib
import re
from pathlib import Path

import pandas as pd

from ml_engine.analysis.dataset_analysis import (
    analyze_dataset,
    get_column_profile,
)

from ml_engine.analysis.data_validation import (
    get_validation_report,
)

from ml_engine.dataset.dataset import (
    validate_dataset,
    remove_duplicates,
)

from ml_engine.training.classification_pipeline import (
    train_classification_pipeline,
)

from ml_engine.training.regression_pipeline import (
    train_regression_pipeline,
)

from ml_engine.training.auto_trainer import auto_train

from ml_engine.training.predictor import (
    predict,
    predict_proba,
)

from ml_engine.training.experiment_tracker import (
    get_experiments,
    get_experiment,
    delete_experiment,
    clear_experiments,
)
from ml_engine.training.model_selector import (
    get_available_models as _get_available_models,
    get_model_parameters as _get_model_parameters,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
UPLOAD_DIR = ARTIFACT_DIR / "uploads"
MODEL_DIR = ARTIFACT_DIR / "models"


def load_uploaded_dataset(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Please upload a dataset.")

    df = pd.read_csv(uploaded_file)
    validate_dataset(df)

    return df


def analyze_uploaded_dataset(df):
    return analyze_dataset(df)


def validate_uploaded_dataset(df, target_column=None):
    return get_validation_report(df, target_column)


def get_dataset_profile(df, column):
    return get_column_profile(df, column)


def get_available_models(task_type):
    return _get_available_models(task_type)


def get_model_parameters(model_name, task_type):
    return _get_model_parameters(model_name, task_type)


def prepare_training_data(df, target_column):
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    df = remove_duplicates(df.copy())

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def train_selected_model(
    df,
    target_column,
    task_type,
    model_name,
    test_size=0.2,
    random_state=42,
    model_params=None,
    dataset_name=None,
):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original_name = Path(dataset_name or "uploaded_dataset.csv").name
    suffix = Path(original_name).suffix or ".csv"
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(original_name).stem).strip("_")
    safe_stem = safe_stem or "dataset"
    fingerprint = hashlib.sha256(
        df.to_csv(index=False).encode("utf-8")
    ).hexdigest()[:12]
    dataset_path = UPLOAD_DIR / f"{safe_stem}_{fingerprint}{suffix.lower()}"
    df.to_csv(dataset_path, index=False)

    if task_type == "classification":
        return train_classification_pipeline(
            file_path=str(dataset_path),
            target_column=target_column,
            model_name=model_name,
            test_size=test_size,
            random_state=random_state,
            model_params=model_params,
        )

    if task_type == "regression":
        return train_regression_pipeline(
            file_path=str(dataset_path),
            target_column=target_column,
            model_name=model_name,
            test_size=test_size,
            random_state=random_state,
            model_params=model_params,
        )

    raise ValueError("Unsupported task type.")


def train_all_models(
    df,
    target_column,
    task_type="classification",
    test_size=0.2,
    random_state=42,
):
    X, y = prepare_training_data(df, target_column)

    return auto_train(
        X=X,
        y=y,
        task_type=task_type,
        test_size=test_size,
        random_state=random_state,
    )


def make_prediction(model_path, input_data):
    return predict(model_path, input_data)


def make_probability_prediction(model_path, input_data):
    return predict_proba(model_path, input_data)


def fetch_experiments():
    return get_experiments()


def get_confusion_matrix(experiment):
    metrics = experiment.get("metrics") or {}
    matrix = metrics.get("confusion_matrix")
    if isinstance(matrix, list) and all(isinstance(row, list) for row in matrix):
        rows = matrix
    elif isinstance(matrix, str):
        if "..." in matrix:
            return None
        rows = [
            [int(value) for value in re.findall(r"-?\d+", row)]
            for row in re.findall(r"\[([^\[\]]+)\]", matrix)
        ]
    else:
        return None

    if not rows or any(not row for row in rows):
        return None
    if any(len(row) != len(rows[0]) for row in rows):
        return None
    if len(rows) != len(rows[0]):
        return None
    if any(not isinstance(value, (int, float)) for row in rows for value in row):
        return None
    return rows


def fetch_saved_datasets():
    if not UPLOAD_DIR.is_dir():
        return []
    return [
        {
            "name": path.name,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "modified_at": path.stat().st_mtime,
        }
        for path in sorted(UPLOAD_DIR.glob("*.csv"))
        if path.is_file()
    ]


def fetch_saved_model_inventory():
    model_root = MODEL_DIR.resolve()
    models = {}
    missing = []

    for experiment in fetch_experiments():
        raw_path = experiment.get("model_path")
        if not raw_path:
            continue
        model_path = Path(raw_path)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        model_path = model_path.resolve()
        try:
            model_path.relative_to(model_root)
        except ValueError:
            missing.append(experiment)
            continue

        if not model_path.is_file():
            missing.append(experiment)
            continue

        artifact = {
            **experiment,
            "artifact_path": str(model_path),
            "artifact_size_bytes": model_path.stat().st_size,
            "is_tracked": True,
        }
        key = str(model_path)
        previous = models.get(key)
        created_at = str(experiment.get("created_at") or "")
        previous_created_at = str((previous or {}).get("created_at") or "")
        if previous is None or created_at >= previous_created_at:
            models[key] = artifact

    for model_path in MODEL_DIR.glob("*.joblib"):
        if not model_path.is_file():
            continue
        resolved_path = model_path.resolve()
        try:
            relative_model_path = resolved_path.relative_to(PROJECT_ROOT)
        except ValueError:
            continue
        key = str(resolved_path)
        if key in models:
            continue
        models[key] = {
            "experiment_id": None,
            "model_name": model_path.stem,
            "model_type": None,
            "dataset_name": None,
            "created_at": None,
            "model_path": str(relative_model_path),
            "artifact_path": str(resolved_path),
            "artifact_size_bytes": resolved_path.stat().st_size,
            "is_tracked": False,
        }

    saved_models = sorted(
        models.values(),
        key=lambda item: item.get("created_at") or "",
        reverse=True,
    )
    return saved_models, missing


def fetch_experiment(experiment_id):
    return get_experiment(experiment_id)


def remove_experiment(experiment_id):
    return delete_experiment(experiment_id)


def remove_all_experiments():
    return clear_experiments()