import hashlib
from io import BytesIO
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from database.dataset_repository import (
    create_dataset,
    get_all_datasets,
    get_dataset,
    get_dataset_by_path,
    update_dataset_target,
)
from database.experiment_repository import (
    delete_experiments_not_in,
    get_experiment_by_source_id,
    persist_experiment_record,
)
from database.evaluation_repository import get_model_evaluations
from database.model_repository import (
    delete_model,
    get_all_models_with_dataset,
    get_model,
    get_model_with_dataset,
)
from database.prediction_repository import (
    create_prediction,
    get_model_predictions,
)
from ml_engine.analysis.data_validation import get_validation_report
from ml_engine.analysis.dataset_analysis import analyze_dataset, get_column_profile
from ml_engine.analysis.feature_importance import get_feature_importance
from ml_engine.dataset.dataset import remove_duplicates, validate_dataset
from ml_engine.training.auto_trainer import auto_train
from ml_engine.training.classification_pipeline import train_classification_pipeline
from ml_engine.training.experiment_tracker import (
    clear_experiments,
    delete_experiment,
    get_experiments,
    update_experiment,
)
from ml_engine.training.model_selector import (
    get_available_models as _get_available_models,
    get_model_parameters as _get_model_parameters,
)
from ml_engine.training.persistence import load_model
from ml_engine.training.predictor import predict, predict_proba
from ml_engine.training.regression_pipeline import train_regression_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
UPLOAD_DIR = PROJECT_ROOT / "datasets" / "uploads"
MODEL_DIR = ARTIFACT_DIR / "models"
LEGACY_UPLOAD_DIR = ARTIFACT_DIR / "uploads"
LEGACY_MODEL_DIR = PROJECT_ROOT / "frontend" / "artifacts" / "models"


def _resolve_within(raw_path, root, label):
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{label} path is outside the allowed directory.") from error
    return resolved


def _relative_project_path(path):
    return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _resolve_dataset_file(raw_path):
    for root in (UPLOAD_DIR, LEGACY_UPLOAD_DIR):
        try:
            return _resolve_within(raw_path, root, "Dataset")
        except (TypeError, ValueError):
            continue
    raise ValueError("Dataset path is outside the allowed directories.")


def _resolve_model_artifact(raw_path):
    model_path = _resolve_within(raw_path, MODEL_DIR, "Model artifact")
    if model_path.is_file():
        return model_path

    legacy_path = (LEGACY_MODEL_DIR / model_path.name).resolve()
    try:
        legacy_path.relative_to(LEGACY_MODEL_DIR.resolve())
    except ValueError:
        return model_path
    return legacy_path if legacy_path.is_file() else model_path


def _json_value(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        missing = pd.isna(value)
    except TypeError:
        missing = False
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def load_uploaded_dataset(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Please upload a dataset.")

    df = pd.read_csv(uploaded_file)
    validate_dataset(df)
    return df


def save_uploaded_dataset(uploaded_file):
    """Validate and register an uploaded CSV without duplicating its artifact."""
    if uploaded_file is None:
        raise ValueError("Please upload a dataset.")

    file_bytes = uploaded_file.getvalue()
    dataset = load_uploaded_dataset(BytesIO(file_bytes))
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_path = UPLOAD_DIR / f"{file_hash}.csv"
    created_file = not stored_path.exists()
    if created_file:
        temporary_path = stored_path.with_suffix(".csv.tmp")
        try:
            temporary_path.write_bytes(file_bytes)
            temporary_path.replace(stored_path)
        except OSError:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

    try:
        dataset_record = create_dataset(
            name=Path(uploaded_file.name).name,
            file_path=_relative_project_path(stored_path),
            file_type="csv",
            rows_count=len(dataset),
            columns_count=len(dataset.columns),
        )
    except (OSError, sqlite3.Error):
        if created_file and stored_path.exists():
            stored_path.unlink()
        raise
    return dataset, dict(dataset_record)


def fetch_registered_datasets():
    """Fetch datasets registered in SQLite."""
    return [dict(row) for row in get_all_datasets()]


def load_saved_dataset(dataset_id):
    """Load a previously uploaded dataset from its validated storage path."""
    dataset_record = get_dataset(dataset_id)
    if dataset_record is None:
        raise ValueError("Dataset record was not found.")

    dataset_path = _resolve_dataset_file(dataset_record["file_path"])
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_record['name']}"
        )

    dataset = pd.read_csv(dataset_path)
    validate_dataset(dataset)
    return dataset, dict(dataset_record)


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
    cleaned = remove_duplicates(df.copy())
    return cleaned.drop(columns=[target_column]), cleaned[target_column]


def _resolve_training_dataset(df, dataset_id=None, dataset_path=None, dataset_name=None):
    if dataset_id is not None:
        dataset_record = get_dataset(dataset_id)
        if dataset_record is None:
            raise ValueError("The selected dataset record no longer exists.")
        stored_path = _resolve_dataset_file(dataset_record["file_path"])
        if dataset_path:
            requested_path = _resolve_dataset_file(dataset_path)
            if requested_path != stored_path:
                raise ValueError("The active dataset path does not match its saved record.")
        if not stored_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {dataset_record['name']}"
            )
        return stored_path, dict(dataset_record)

    if dataset_path:
        stored_path = _resolve_dataset_file(dataset_path)
        if not stored_path.is_file():
            raise FileNotFoundError("The active dataset file is missing.")
        relative_path = _relative_project_path(stored_path)
        dataset_record = get_dataset_by_path(relative_path)
        if dataset_record is None:
            dataset_record = create_dataset(
                name=Path(dataset_name or stored_path.name).name,
                file_path=relative_path,
                rows_count=len(df),
                columns_count=len(df.columns),
            )
        return stored_path, dict(dataset_record)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    fingerprint = hashlib.sha256(csv_bytes).hexdigest()
    stored_path = UPLOAD_DIR / f"{fingerprint}.csv"
    created_file = not stored_path.exists()
    if created_file:
        temporary_path = stored_path.with_suffix(".csv.tmp")
        temporary_path.write_bytes(csv_bytes)
        temporary_path.replace(stored_path)

    try:
        dataset_record = create_dataset(
            name=Path(dataset_name or stored_path.name).name,
            file_path=_relative_project_path(stored_path),
            rows_count=len(df),
            columns_count=len(df.columns),
        )
    except (OSError, sqlite3.Error):
        if created_file and stored_path.exists():
            stored_path.unlink()
        raise
    return stored_path, dict(dataset_record)


def _experiment_dataset_id(experiment, dataset_names, dataset_paths):
    raw_name = experiment.get("dataset_name")
    if not raw_name:
        return None
    name = Path(str(raw_name)).name
    record = dataset_names.get(name) or dataset_paths.get(name)
    if record is None:
        record = dataset_names.get(str(raw_name))
    return record["id"] if record else None


def sync_experiments_to_database(dataset_links=None):
    """Synchronize JSON experiment tracking into its normalized SQLite catalog."""
    experiments = get_experiments()
    if not isinstance(experiments, list):
        raise ValueError("Experiment tracking data must be a JSON list.")

    dataset_names = {}
    dataset_paths = {}
    for row in get_all_datasets():
        record = dict(row)
        dataset_names.setdefault(record["name"], record)
        dataset_paths.setdefault(Path(record["file_path"]).name, record)

    for experiment in experiments:
        dataset_name = Path(str(experiment.get("dataset_name") or "")).name
        if not dataset_name or dataset_name in dataset_names:
            continue
        for root in (UPLOAD_DIR, LEGACY_UPLOAD_DIR):
            candidate = root / dataset_name
            if not candidate.is_file():
                continue
            dataset = pd.read_csv(candidate)
            validate_dataset(dataset)
            record = create_dataset(
                name=dataset_name,
                file_path=_relative_project_path(candidate),
                rows_count=len(dataset),
                columns_count=len(dataset.columns),
            )
            record = dict(record)
            dataset_names.setdefault(record["name"], record)
            dataset_paths.setdefault(Path(record["file_path"]).name, record)
            break

    dataset_links = dataset_links or {}
    source_ids = []
    for experiment in experiments:
        source_id = experiment.get("experiment_id")
        if source_id:
            source_ids.append(str(source_id))
        link = dataset_links.get(str(source_id), {})
        dataset_id = link.get("dataset_id")
        if dataset_id is None:
            dataset_id = _experiment_dataset_id(
                experiment,
                dataset_names,
                dataset_paths,
            )
        target_column = link.get("target_column")
        if target_column is None:
            parameters = experiment.get("parameters") or {}
            target_column = parameters.get("target_column")
        persisted = persist_experiment_record(
            experiment,
            dataset_id=dataset_id,
            target_column=target_column,
        )
        experiment["database_experiment_id"] = persisted["experiment_id"]
        experiment["database_model_id"] = persisted["model_id"]
        experiment["database_dataset_id"] = persisted["dataset_id"]

    delete_experiments_not_in(source_ids)
    return experiments


def _persist_training_result(result, dataset_record, target_column):
    experiment = result.get("experiment")
    if not isinstance(experiment, dict):
        result["database_persistence_error"] = (
            "The training pipeline returned no experiment record to synchronize."
        )
        return

    experiment["dataset_name"] = dataset_record["name"]
    parameters = dict(experiment.get("parameters") or {})
    parameters["target_column"] = target_column
    experiment["parameters"] = parameters
    update_experiment(
        experiment["experiment_id"],
        dataset_name=dataset_record["name"],
        parameters=parameters,
    )

    try:
        update_dataset_target(dataset_record["id"], target_column)
        synced = sync_experiments_to_database(
            {
                str(experiment["experiment_id"]): {
                    "dataset_id": dataset_record["id"],
                    "target_column": target_column,
                }
            }
        )
        saved = next(
            (
                item for item in synced
                if item.get("experiment_id") == experiment["experiment_id"]
            ),
            None,
        )
        if saved:
            result["database_experiment_id"] = saved.get("database_experiment_id")
            result["database_model_id"] = saved.get("database_model_id")
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        result["database_persistence_error"] = str(error)


def train_selected_model(
    df,
    target_column,
    task_type,
    model_name,
    test_size=0.2,
    random_state=42,
    model_params=None,
    dataset_name=None,
    dataset_id=None,
    dataset_path=None,
    cross_validation_folds=None,
    tuning_grid=None,
    tuning_cv=5,
):
    """Train one model from a saved dataset and synchronize its experiment."""
    stored_path, dataset_record = _resolve_training_dataset(
        df,
        dataset_id=dataset_id,
        dataset_path=dataset_path,
        dataset_name=dataset_name,
    )
    pipeline = {
        "classification": train_classification_pipeline,
        "regression": train_regression_pipeline,
    }.get(task_type)
    if pipeline is None:
        raise ValueError("Unsupported task type.")

    result = pipeline(
        file_path=str(stored_path),
        target_column=target_column,
        model_name=model_name,
        test_size=test_size,
        random_state=random_state,
        model_params=model_params,
        cross_validation_folds=cross_validation_folds,
        tuning_grid=tuning_grid,
        tuning_cv=tuning_cv,
    )
    _persist_training_result(result, dataset_record, target_column)
    return result


def train_all_models(
    df,
    target_column,
    task_type="classification",
    test_size=0.2,
    random_state=42,
    dataset_id=None,
    dataset_path=None,
    dataset_name=None,
):
    """Train and persist every registered algorithm for one dataset and task."""
    stored_path, dataset_record = _resolve_training_dataset(
        df,
        dataset_id=dataset_id,
        dataset_path=dataset_path,
        dataset_name=dataset_name,
    )
    training_df = pd.read_csv(stored_path)
    X, y = prepare_training_data(training_df, target_column)
    result = auto_train(
        X=X,
        y=y,
        task_type=task_type,
        test_size=test_size,
        random_state=random_state,
        save_all_models=True,
        dataset_name=dataset_record["name"],
    )

    errors = []
    dataset_links = {}
    for experiment in result.get("experiments", []):
        parameters = dict(experiment.get("parameters") or {})
        parameters["target_column"] = target_column
        experiment["parameters"] = parameters
        update_experiment(
            experiment["experiment_id"],
            dataset_name=dataset_record["name"],
            parameters=parameters,
        )
        dataset_links[str(experiment["experiment_id"])] = {
            "dataset_id": dataset_record["id"],
            "target_column": target_column,
        }
        persistence_error = result["results"][experiment["model_name"]].get(
            "persistence_error"
        )
        if persistence_error:
            errors.append(f'{experiment["model_name"]}: {persistence_error}')

    try:
        update_dataset_target(dataset_record["id"], target_column)
        synced = sync_experiments_to_database(dataset_links)
        synced_by_id = {
            item.get("experiment_id"): item for item in synced
        }
        for experiment in result.get("experiments", []):
            record = synced_by_id.get(experiment.get("experiment_id"))
            if record:
                experiment["database_experiment_id"] = record.get(
                    "database_experiment_id"
                )
                experiment["database_model_id"] = record.get(
                    "database_model_id"
                )
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        errors.append(str(error))
    if errors:
        result["database_persistence_errors"] = errors
    return result


def make_prediction(model_path, input_data):
    return predict(model_path, input_data)


def make_probability_prediction(model_path, input_data):
    return predict_proba(model_path, input_data)


def fetch_experiments():
    return sync_experiments_to_database()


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
    """Return registered datasets with availability derived from their real files."""
    records = []
    for row in get_all_datasets():
        record = dict(row)
        try:
            dataset_path = _resolve_dataset_file(record["file_path"])
        except ValueError:
            record["is_available"] = False
            record["size_bytes"] = None
        else:
            record["is_available"] = dataset_path.is_file()
            record["size_bytes"] = (
                dataset_path.stat().st_size if dataset_path.is_file() else None
            )
        records.append(record)
    return records


def fetch_saved_model_inventory():
    """Return only SQLite-tracked models whose artifact paths are safe to access."""
    experiments = fetch_experiments()
    experiment_by_id = {
        item.get("experiment_id"): item
        for item in experiments
        if item.get("experiment_id")
    }
    models = []
    missing = []

    for row in get_all_models_with_dataset():
        model = dict(row)
        experiment = experiment_by_id.get(model.get("source_experiment_id"))
        raw_path = model.get("model_path")
        try:
            artifact_path = _resolve_model_artifact(raw_path)
        except (TypeError, ValueError):
            missing.append(
                {
                    "experiment_id": model.get("source_experiment_id"),
                    "model_name": model.get("name"),
                    "model_path": raw_path,
                }
            )
            continue
        if not artifact_path.is_file():
            missing.append(
                {
                    "experiment_id": model.get("source_experiment_id"),
                    "model_name": model.get("name"),
                    "model_path": raw_path,
                }
            )
            continue

        model.update(
            {
                "experiment_id": model.get("source_experiment_id"),
                "model_name": model.get("name"),
                "model_type": model.get("task_type"),
                "artifact_path": str(artifact_path),
                "artifact_size_bytes": artifact_path.stat().st_size,
                "artifact_is_legacy": not artifact_path.is_relative_to(MODEL_DIR.resolve()),
                "is_tracked": True,
                "metrics": (
                    (experiment or {}).get("metrics")
                    or {
                        item["metric_name"]: item["metric_value"]
                        for item in get_model_evaluations(model["id"])
                    }
                ),
                "parameters": (experiment or {}).get("parameters") or {},
            }
        )
        models.append(model)
    return models, missing


def fetch_experiment(experiment_id):
    return next(
        (
            item for item in fetch_experiments()
            if item.get("experiment_id") == experiment_id
        ),
        None,
    )


def get_heldout_predictions(experiment_id):
    """Recreate a logged test split and predictions for a tracked real model."""
    experiment = fetch_experiment(experiment_id)
    if experiment is None:
        raise ValueError("Experiment record was not found.")
    db_experiment = get_experiment_by_source_id(experiment_id)
    if db_experiment is None or db_experiment["dataset_id"] is None:
        raise ValueError("The experiment is not linked to an available dataset record.")
    model_record = get_model_with_dataset(experiment.get("database_model_id"))
    if model_record is None:
        raise ValueError("A saved model artifact is not linked to this experiment.")

    dataset, _ = load_saved_dataset(db_experiment["dataset_id"])
    target_column = db_experiment["target_column"]
    if not target_column or target_column not in dataset.columns:
        raise ValueError("The experiment target column is unavailable in its dataset.")
    X, y = prepare_training_data(dataset, target_column)
    parameters = experiment.get("parameters") or {}
    test_size = float(parameters.get("test_size", 0.2))
    random_state = int(parameters.get("random_state", 42))
    from sklearn.model_selection import train_test_split

    stratify = y if experiment.get("model_type") == "classification" else None
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    model_path = _resolve_model_artifact(model_record["model_path"])
    if not model_path.is_file():
        raise FileNotFoundError("The saved model artifact is missing.")
    model = load_model(str(model_path))
    predictions = model.predict(X_test)
    return pd.DataFrame(
        {
            "Actual": pd.Series(y_test).reset_index(drop=True),
            "Predicted": pd.Series(predictions).reset_index(drop=True),
        }
    )


def remove_experiment(experiment_id):
    if not delete_experiment(experiment_id):
        return False
    try:
        sync_experiments_to_database()
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        raise RuntimeError(
            "The JSON experiment record was removed, but SQLite synchronization "
            f"failed and will need reconciliation: {error}"
        ) from error
    return True


def remove_all_experiments():
    clear_experiments()
    try:
        return sync_experiments_to_database()
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        raise RuntimeError(
            "JSON experiment history was cleared, but SQLite synchronization "
            f"failed and will need reconciliation: {error}"
        ) from error


def _load_saved_model(model_id):
    model_record = get_model_with_dataset(model_id)
    if model_record is None:
        raise ValueError("Saved model record was not found.")
    record = dict(model_record)
    model_path = _resolve_model_artifact(record["model_path"])
    if not model_path.is_file():
        raise FileNotFoundError("The saved model artifact is missing.")
    model = load_model(str(model_path))

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None and record.get("dataset_path"):
        dataset_path = _resolve_dataset_file(record["dataset_path"])
        if dataset_path.is_file():
            columns = pd.read_csv(dataset_path, nrows=0).columns.tolist()
            target_column = record.get("target_column")
            feature_names = [
                column for column in columns if column != target_column
            ]
    if feature_names is None or len(feature_names) == 0:
        raise ValueError(
            "The saved model does not expose a feature schema for prediction."
        )

    return model, record, [str(column) for column in feature_names]


def get_prediction_example(model_id):
    model, record, feature_names = _load_saved_model(model_id)
    del model
    dataset_path = record.get("dataset_path")
    if dataset_path:
        resolved_path = _resolve_dataset_file(dataset_path)
        if resolved_path.is_file():
            dataset = pd.read_csv(resolved_path)
            target_column = record.get("target_column")
            if target_column in dataset.columns:
                dataset = dataset.drop(columns=[target_column])
            if set(feature_names).issubset(dataset.columns):
                return dataset.loc[:, feature_names].head(1).copy()
    return pd.DataFrame([{name: None for name in feature_names}])


def get_saved_model_feature_importance(model_id):
    model, _, feature_names = _load_saved_model(model_id)
    return get_feature_importance(model, feature_names)


def _validate_prediction_input(model, feature_names, input_data):
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Prediction input must be a dictionary or pandas DataFrame.")
    if input_data.empty:
        raise ValueError("Prediction input must contain at least one row.")

    provided = list(input_data.columns)
    missing = [name for name in feature_names if name not in provided]
    extra = [name for name in provided if name not in feature_names]
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing features: {missing}")
        if extra:
            details.append(f"unexpected features: {extra}")
        raise ValueError("Prediction columns do not match the saved model (" + "; ".join(details) + ").")

    prepared = input_data.loc[:, feature_names].copy()
    preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
    if preprocessor is not None:
        numeric_columns = []
        for name, _, columns in getattr(preprocessor, "transformers_", []):
            if name == "num":
                numeric_columns = list(columns)
                break
        for column in numeric_columns:
            converted = pd.to_numeric(prepared[column], errors="coerce")
            invalid = prepared[column].notna() & converted.isna()
            if invalid.any():
                rows = (np.flatnonzero(invalid.to_numpy()) + 1).tolist()
                raise ValueError(
                    f"Numeric feature '{column}' has incompatible values at input row(s) {rows}."
                )
            prepared[column] = converted
    return prepared


def predict_saved_model(model_id, input_data):
    """Validate, predict, and persist one single-row or batch request."""
    model, _, feature_names = _load_saved_model(model_id)
    prepared = _validate_prediction_input(model, feature_names, input_data)
    predicted = model.predict(prepared)
    predictions = [_json_value(value) for value in np.asarray(predicted).tolist()]
    output = prepared.copy()
    output.insert(len(output.columns), "Prediction", predictions)
    prediction_result = {"predictions": predictions}

    probability_rows = None
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(prepared))
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        classes = getattr(estimator, "classes_", range(probabilities.shape[1]))
        classes = [_json_value(value) for value in classes]
        probability_rows = [
            {
                str(class_name): float(probability)
                for class_name, probability in zip(classes, row)
            }
            for row in probabilities
        ]
        prediction_result["probabilities"] = probability_rows
        for class_name in classes:
            output[f"Probability: {class_name}"] = [
                row[str(class_name)] for row in probability_rows
            ]

    input_rows = _json_value(prepared.to_dict(orient="records"))
    prediction_id = create_prediction(
        model_id,
        input_rows,
        _json_value(prediction_result),
    )["lastrowid"]
    return output, prediction_id


def fetch_prediction_history(model_id):
    return [dict(row) for row in get_model_predictions(model_id)]


def delete_saved_model(model_id):
    """Remove a tracked model and its artifact, preserving shared artifacts."""
    model_record = get_model(model_id)
    if model_record is None:
        raise ValueError("Saved model record was not found.")

    record = dict(model_record)
    artifact_path = _resolve_model_artifact(record["model_path"])
    source_id = record.get("source_experiment_id")
    updated_tracker = False
    if source_id:
        updated_tracker = update_experiment(
            source_id,
            model_path=None,
        )

    other_models = [
        dict(item)
        for item in get_all_models_with_dataset()
        if item["id"] != model_id
    ]
    shared = False
    for item in other_models:
        try:
            other_path = _resolve_model_artifact(item["model_path"])
        except (TypeError, ValueError):
            continue
        if other_path == artifact_path:
            shared = True
            break

    is_legacy_artifact = not artifact_path.is_relative_to(MODEL_DIR.resolve())
    if artifact_path.is_file() and not shared and not is_legacy_artifact:
        try:
            artifact_path.unlink()
        except OSError:
            if updated_tracker:
                update_experiment(source_id, model_path=record["model_path"])
            raise

    if updated_tracker:
        try:
            sync_experiments_to_database()
        except (OSError, sqlite3.Error, TypeError, ValueError) as error:
            raise RuntimeError(
                "The artifact was removed and its tracker reference cleared, but "
                f"SQLite model metadata needs reconciliation: {error}"
            ) from error
    else:
        delete_model(model_id)
    return True
