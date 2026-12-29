import json
import math
import numbers

from database.connection import execute_query, fetch_one, fetch_all, get_connection


def _json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _json_dump(value):
    return json.dumps(value, default=_json_default, allow_nan=False)


def create_experiment(
    name,
    dataset_id=None,
    task_type=None,
    algorithm=None,
    target_column=None,
    status="completed",
    source_experiment_id=None,
    parameters=None,
    metrics=None,
):
    """Save an experiment and its serialized training details."""
    query = """
        INSERT INTO experiments (
            name, dataset_id, task_type, algorithm, target_column, status,
            source_experiment_id, parameters_json, metrics_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    return execute_query(
        query,
        (
            name,
            dataset_id,
            task_type,
            algorithm,
            target_column,
            status,
            source_experiment_id,
            _json_dump(parameters or {}),
            _json_dump(metrics or {}),
        ),
    )


def persist_experiment_record(experiment, dataset_id=None, target_column=None):
    """Idempotently mirror one JSON experiment and its model metrics to SQLite."""
    source_id = experiment.get("experiment_id")
    if not source_id:
        raise ValueError("An experiment ID is required for persistence.")

    model_name = str(experiment.get("model_name") or "Model")
    task_type = experiment.get("model_type")
    dataset_name = experiment.get("dataset_name")
    model_path = experiment.get("model_path")
    parameters = experiment.get("parameters") or {}
    metrics = experiment.get("metrics") or {}
    created_at = experiment.get("created_at")
    name = f"{dataset_name} - {model_name}" if dataset_name else model_name

    connection = get_connection()
    try:
        existing = connection.execute(
            "SELECT id FROM experiments WHERE source_experiment_id = ?",
            (str(source_id),),
        ).fetchone()
        if existing:
            db_experiment_id = existing["id"]
            connection.execute(
                """
                UPDATE experiments
                SET name = ?, dataset_id = COALESCE(?, dataset_id),
                    task_type = ?, algorithm = ?,
                    target_column = COALESCE(?, target_column),
                    status = 'completed', parameters_json = ?,
                    metrics_json = ?, created_at = COALESCE(?, created_at)
                WHERE id = ?
                """,
                (
                    name,
                    dataset_id,
                    task_type,
                    model_name,
                    target_column,
                    _json_dump(parameters),
                    _json_dump(metrics),
                    created_at,
                    db_experiment_id,
                ),
            )
        else:
            cursor = connection.execute(
                """
                INSERT INTO experiments (
                    name, dataset_id, task_type, algorithm, target_column,
                    status, source_experiment_id, parameters_json, metrics_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, 'completed', ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))
                """,
                (
                    name,
                    dataset_id,
                    task_type,
                    model_name,
                    target_column,
                    str(source_id),
                    _json_dump(parameters),
                    _json_dump(metrics),
                    created_at,
                ),
            )
            db_experiment_id = cursor.lastrowid

        model = connection.execute(
            "SELECT id FROM models WHERE source_experiment_id = ?",
            (str(source_id),),
        ).fetchone()

        db_model_id = None
        if model_path:
            if model:
                db_model_id = model["id"]
                connection.execute(
                    """
                    UPDATE models
                    SET experiment_id = ?, name = ?, algorithm = ?, model_path = ?,
                        task_type = ?, created_at = COALESCE(?, created_at)
                    WHERE id = ?
                    """,
                    (
                        db_experiment_id,
                        model_name,
                        model_name,
                        str(model_path),
                        task_type,
                        created_at,
                        db_model_id,
                    ),
                )
            else:
                cursor = connection.execute(
                    """
                    INSERT INTO models (
                        experiment_id, name, algorithm, model_path, task_type,
                        source_experiment_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))
                    """,
                    (
                        db_experiment_id,
                        model_name,
                        model_name,
                        str(model_path),
                        task_type,
                        str(source_id),
                        created_at,
                    ),
                )
                db_model_id = cursor.lastrowid

            connection.execute(
                "DELETE FROM evaluations WHERE model_id = ?",
                (db_model_id,),
            )
            evaluation_rows = []
            for metric_name, metric_value in metrics.items():
                if isinstance(metric_value, bool) or not isinstance(metric_value, numbers.Real):
                    continue
                numeric_value = float(metric_value)
                if math.isfinite(numeric_value):
                    evaluation_rows.append(
                        (db_model_id, str(metric_name), numeric_value)
                    )
            connection.executemany(
                """
                INSERT INTO evaluations (model_id, metric_name, metric_value)
                VALUES (?, ?, ?)
                """,
                evaluation_rows,
            )
        elif model:
            connection.execute(
                "DELETE FROM models WHERE id = ?",
                (model["id"],),
            )

        connection.commit()
        stored_dataset_id = connection.execute(
            "SELECT dataset_id FROM experiments WHERE id = ?",
            (db_experiment_id,),
        ).fetchone()["dataset_id"]
        return {
            "experiment_id": db_experiment_id,
            "model_id": db_model_id,
            "dataset_id": stored_dataset_id,
        }
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_experiments_not_in(source_ids):
    """Remove stale JSON-mirror rows while preserving unrelated legacy rows."""
    source_ids = {str(source_id) for source_id in source_ids if source_id}
    connection = get_connection()
    try:
        rows = connection.execute(
            "SELECT id, source_experiment_id FROM experiments "
            "WHERE source_experiment_id IS NOT NULL"
        ).fetchall()
        stale_ids = [
            row["id"]
            for row in rows
            if row["source_experiment_id"] not in source_ids
        ]
        if stale_ids:
            connection.executemany(
                "DELETE FROM experiments WHERE id = ?",
                [(experiment_id,) for experiment_id in stale_ids],
            )
        connection.commit()
        return len(stale_ids)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_all_synced_experiments():
    """Delete JSON-mirrored experiments; saved models are detached by FK rules."""
    return execute_query(
        "DELETE FROM experiments WHERE source_experiment_id IS NOT NULL"
    )


def get_experiment(experiment_id):
    """Get an experiment by ID."""
    query = """
        SELECT experiments.*, datasets.name AS dataset_name
        FROM experiments
        LEFT JOIN datasets ON experiments.dataset_id = datasets.id
        WHERE experiments.id = ?
    """
    return fetch_one(query, (experiment_id,))


def get_experiment_by_source_id(source_experiment_id):
    """Find a synchronized experiment by its JSON tracker identifier."""
    return fetch_one(
        """
        SELECT experiments.*, datasets.name AS dataset_name
        FROM experiments
        LEFT JOIN datasets ON experiments.dataset_id = datasets.id
        WHERE experiments.source_experiment_id = ?
        LIMIT 1
        """,
        (str(source_experiment_id),),
    )


def get_all_experiments():
    """Get all experiments with dataset information."""
    query = """
        SELECT experiments.*, datasets.name AS dataset_name
        FROM experiments
        LEFT JOIN datasets ON experiments.dataset_id = datasets.id
        ORDER BY experiments.created_at DESC
    """
    return fetch_all(query)


def update_experiment_status(experiment_id, status):
    """Update experiment status."""
    return execute_query(
        "UPDATE experiments SET status = ? WHERE id = ?",
        (status, experiment_id),
    )


def delete_experiment(experiment_id):
    """Delete an experiment record."""
    return execute_query("DELETE FROM experiments WHERE id = ?", (experiment_id,))
