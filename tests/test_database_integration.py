import sqlite3

import numpy as np
import pandas as pd

from database import connection
from database.dataset_repository import create_dataset
from database.experiment_repository import persist_experiment_record


def test_experiment_sync_is_idempotent(tmp_path, monkeypatch):
    database_path = tmp_path / "model_lab.db"
    monkeypatch.setattr(connection, "DATABASE_PATH", database_path)

    connection.initialize_database()
    connection.initialize_database()

    dataset = create_dataset(
        name="sample.csv",
        file_path="datasets/uploads/sample.csv",
        rows_count=4,
        columns_count=2,
    )
    experiment = {
        "experiment_id": "source-1",
        "model_name": "Logistic Regression",
        "model_type": "classification",
        "dataset_name": "sample.csv",
        "model_path": "artifacts/models/sample.joblib",
        "parameters": {"target_column": "target"},
        "metrics": {"accuracy": 0.75, "confusion_matrix": [[2, 0], [1, 1]]},
    }

    first = persist_experiment_record(
        experiment,
        dataset_id=dataset["id"],
        target_column="target",
    )
    second = persist_experiment_record(
        experiment,
        dataset_id=dataset["id"],
        target_column="target",
    )

    with connection.get_connection() as database:
        assert database.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1
        assert first["experiment_id"] == second["experiment_id"]
        assert first["model_id"] == second["model_id"]


def test_upload_registers_once_and_saved_dataset_reloads(tmp_path, monkeypatch):
    from frontend.services import ml_service

    upload_dir = tmp_path / "datasets" / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(connection, "DATABASE_PATH", tmp_path / "database.db")
    monkeypatch.setattr(ml_service, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ml_service, "UPLOAD_DIR", upload_dir)
    connection.initialize_database()

    class UploadedCsv:
        name = "sample.csv"

        def getvalue(self):
            return b"feature,target\n1,no\n2,yes\n3,no\n4,yes\n"

    first_dataset, first_record = ml_service.save_uploaded_dataset(UploadedCsv())
    second_dataset, second_record = ml_service.save_uploaded_dataset(UploadedCsv())
    reloaded, reloaded_record = ml_service.load_saved_dataset(first_record["id"])

    assert first_dataset.equals(second_dataset)
    assert first_dataset.equals(reloaded)
    assert first_record["id"] == second_record["id"] == reloaded_record["id"]
    assert len(list(upload_dir.glob("*.csv"))) == 1
    with connection.get_connection() as database:
        assert database.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 1


def test_legacy_duplicate_records_are_normalized(tmp_path, monkeypatch):
    database_path = tmp_path / "legacy.db"
    monkeypatch.setattr(connection, "DATABASE_PATH", database_path)

    with sqlite3.connect(database_path) as database:
        database.executescript(
            """
            CREATE TABLE datasets (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, file_path TEXT NOT NULL,
                file_type TEXT, rows_count INTEGER, columns_count INTEGER,
                target_column TEXT, created_at TEXT
            );
            CREATE TABLE experiments (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, dataset_id INTEGER,
                task_type TEXT, algorithm TEXT, target_column TEXT, status TEXT,
                created_at TEXT, source_experiment_id TEXT
            );
            CREATE TABLE models (
                id INTEGER PRIMARY KEY, experiment_id INTEGER, name TEXT NOT NULL,
                algorithm TEXT NOT NULL, model_path TEXT NOT NULL, task_type TEXT,
                created_at TEXT, source_experiment_id TEXT
            );
            CREATE TABLE evaluations (
                id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL,
                metric_name TEXT NOT NULL, metric_value REAL, created_at TEXT
            );
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL,
                input_data TEXT NOT NULL, prediction_result TEXT, created_at TEXT
            );
            INSERT INTO datasets VALUES
                (1, 'sample.csv', 'datasets/sample.csv', 'csv', 4, 2, NULL, NULL),
                (2, 'sample.csv', 'datasets/sample.csv', 'csv', 4, 2, 'target', NULL);
            INSERT INTO experiments VALUES
                (1, 'first', 1, 'classification', 'LR', 'target', 'completed', NULL, 'source-1'),
                (2, 'duplicate', 2, 'classification', 'LR', 'target', 'completed', NULL, 'source-1');
            INSERT INTO models VALUES
                (1, 1, 'LR', 'LR', 'one.joblib', 'classification', NULL, 'source-1'),
                (2, 2, 'LR', 'LR', 'two.joblib', 'classification', NULL, 'source-1');
            INSERT INTO evaluations VALUES
                (1, 1, 'accuracy', 0.75, NULL),
                (2, 2, 'accuracy', 0.75, NULL);
            INSERT INTO predictions VALUES
                (1, 1, '{}', '[]', NULL),
                (2, 2, '{}', '[]', NULL);
            """
        )

    connection.initialize_database()
    connection.initialize_database()

    with connection.get_connection() as database:
        assert database.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 1
        assert database.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 2
        assert database.execute(
            "SELECT dataset_id FROM experiments"
        ).fetchone()[0] == 1


def test_training_evaluation_and_prediction_round_trip(tmp_path, monkeypatch):
    from frontend.services import ml_service
    from ml_engine.training import experiment_tracker

    upload_dir = tmp_path / "datasets" / "uploads"
    model_dir = tmp_path / "artifacts" / "models"
    upload_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(connection, "DATABASE_PATH", tmp_path / "database.db")
    monkeypatch.setattr(ml_service, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ml_service, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(ml_service, "MODEL_DIR", model_dir)
    monkeypatch.setattr(experiment_tracker, "EXPERIMENT_DIR", str(tmp_path / "history"))
    monkeypatch.setattr(
        experiment_tracker,
        "EXPERIMENT_FILE",
        str(tmp_path / "history" / "experiments.json"),
    )
    monkeypatch.setattr(
        experiment_tracker,
        "LEGACY_EXPERIMENT_FILE",
        str(tmp_path / "legacy" / "experiments.json"),
    )
    connection.initialize_database()

    features = pd.DataFrame(
        {
            "number": np.arange(40),
            "category": ["a", "b"] * 20,
        }
    )
    datasets = [
        ("classification", "label", ["no", "yes"] * 20, "Logistic Regression"),
        (
            "regression",
            "target",
            np.arange(40, dtype=float) * 2 + np.tile([0.0, 1.0], 20),
            "Linear Regression",
        ),
    ]

    classification_dataset_id = None
    for task_type, target, target_values, model_name in datasets:
        dataset = features.copy()
        dataset[target] = target_values
        filename = f"{task_type}.csv"
        dataset_path = upload_dir / filename
        dataset.to_csv(dataset_path, index=False)
        relative_path = dataset_path.relative_to(tmp_path).as_posix()
        dataset_record = create_dataset(
            name=filename,
            file_path=relative_path,
            rows_count=len(dataset),
            columns_count=len(dataset.columns),
        )
        if task_type == "classification":
            classification_dataset_id = dataset_record["id"]

        result = ml_service.train_selected_model(
            dataset,
            target,
            task_type,
            model_name,
            test_size=0.25,
            random_state=42,
            dataset_id=dataset_record["id"],
            dataset_path=relative_path,
            dataset_name=filename,
        )
        experiment_id = result["experiment"]["experiment_id"]
        model_id = result["database_model_id"]

        assert result["model_path"]
        assert result["metrics"]
        assert (tmp_path / result["model_path"]).is_file()
        heldout = ml_service.get_heldout_predictions(experiment_id)
        assert len(heldout) == len(result["predictions"])
        predicted, prediction_id = ml_service.predict_saved_model(
            model_id,
            features.iloc[:2],
        )
        assert len(predicted) == 2
        assert prediction_id is not None
        assert len(ml_service.fetch_prediction_history(model_id)) == 1

    all_models_result = ml_service.train_all_models(
        features.assign(label=["no", "yes"] * 20),
        "label",
        task_type="classification",
        test_size=0.25,
        random_state=42,
        dataset_id=classification_dataset_id,
        dataset_path="datasets/uploads/classification.csv",
        dataset_name="classification.csv",
    )
    assert all_models_result["experiments"]
    assert not all_models_result.get("database_persistence_errors")
    assert all(
        experiment.get("database_model_id")
        for experiment in all_models_result["experiments"]
    )

    inventory, missing = ml_service.fetch_saved_model_inventory()
    assert len(inventory) == 2 + len(all_models_result["experiments"])
    assert not missing

    regression_artifact = tmp_path / result["model_path"]
    regression_model_id = result["database_model_id"]
    assert ml_service.remove_experiment(experiment_id)
    assert regression_artifact.is_file()
    remaining_models, missing = ml_service.fetch_saved_model_inventory()
    assert regression_model_id in {model["id"] for model in remaining_models}
    assert not missing
