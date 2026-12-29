
from database.connection import execute_query, fetch_one, fetch_all


def create_evaluation(model_id, metric_name, metric_value):
    """Save a model evaluation metric."""

    query = """
        INSERT INTO evaluations (
            model_id,
            metric_name,
            metric_value
        )
        VALUES (?, ?, ?)
        ON CONFLICT(model_id, metric_name) DO UPDATE SET
            metric_value = excluded.metric_value,
            created_at = CURRENT_TIMESTAMP
    """

    return execute_query(
        query,
        (model_id, metric_name, float(metric_value))
    )


def create_evaluations(model_id, metrics):
    """Save multiple evaluation metrics."""

    query = """
        INSERT INTO evaluations (
            model_id,
            metric_name,
            metric_value
        )
        VALUES (?, ?, ?)
        ON CONFLICT(model_id, metric_name) DO UPDATE SET
            metric_value = excluded.metric_value,
            created_at = CURRENT_TIMESTAMP
    """

    connection_result = None

    from database.connection import get_connection

    connection = get_connection()

    try:
        records = [
            (model_id, name, float(value))
            for name, value in metrics.items()
        ]

        connection.executemany(query, records)
        connection.commit()

        connection_result = len(records)

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()

    return connection_result


def get_evaluation(evaluation_id):
    """Get a specific evaluation."""

    query = """
        SELECT *
        FROM evaluations
        WHERE id = ?
    """

    return fetch_one(query, (evaluation_id,))


def get_model_evaluations(model_id):
    """Get all metrics for a specific model."""

    query = """
        SELECT *
        FROM evaluations
        WHERE model_id = ?
        ORDER BY created_at DESC
    """

    return fetch_all(query, (model_id,))


def delete_model_evaluations(model_id):
    """Delete all evaluation records for a model."""

    query = """
        DELETE FROM evaluations
        WHERE model_id = ?
    """

    return execute_query(query, (model_id,))
