
from database.connection import execute_query, fetch_one, fetch_all


def create_model(
    name,
    algorithm,
    model_path,
    experiment_id=None,
    task_type=None
):
    """Save trained model information."""

    query = """
        INSERT INTO models (
            experiment_id,
            name,
            algorithm,
            model_path,
            task_type
        )
        VALUES (?, ?, ?, ?, ?)
    """

    return execute_query(
        query,
        (
            experiment_id,
            name,
            algorithm,
            str(model_path),
            task_type
        )
    )


def get_model(model_id):
    """Get model information by ID."""

    query = """
        SELECT
            models.*,
            experiments.name AS experiment_name
        FROM models
        LEFT JOIN experiments
            ON models.experiment_id = experiments.id
        WHERE models.id = ?
    """

    return fetch_one(query, (model_id,))


def get_all_models():
    """Get all saved models."""

    query = """
        SELECT
            models.*,
            experiments.name AS experiment_name
        FROM models
        LEFT JOIN experiments
            ON models.experiment_id = experiments.id
        ORDER BY models.created_at DESC
    """

    return fetch_all(query)


def get_model_by_source_experiment(source_experiment_id):
    """Get a saved model linked to a JSON experiment ID."""
    query = """
        SELECT
            models.*,
            experiments.name AS experiment_name,
            experiments.target_column,
            datasets.name AS dataset_name,
            datasets.file_path AS dataset_path
        FROM models
        LEFT JOIN experiments ON models.experiment_id = experiments.id
        LEFT JOIN datasets ON experiments.dataset_id = datasets.id
        WHERE models.source_experiment_id = ?
    """
    return fetch_one(query, (str(source_experiment_id),))


def get_model_with_dataset(model_id):
    """Get one saved model together with its dataset and target metadata."""
    query = """
        SELECT
            models.*,
            experiments.name AS experiment_name,
            experiments.target_column,
            datasets.name AS dataset_name,
            datasets.file_path AS dataset_path
        FROM models
        LEFT JOIN experiments ON models.experiment_id = experiments.id
        LEFT JOIN datasets ON experiments.dataset_id = datasets.id
        WHERE models.id = ?
    """
    return fetch_one(query, (model_id,))


def get_all_models_with_dataset():
    """Get saved models together with their experiment and dataset metadata."""
    query = """
        SELECT
            models.*,
            experiments.name AS experiment_name,
            experiments.target_column,
            datasets.name AS dataset_name,
            datasets.file_path AS dataset_path
        FROM models
        LEFT JOIN experiments ON models.experiment_id = experiments.id
        LEFT JOIN datasets ON experiments.dataset_id = datasets.id
        ORDER BY models.created_at DESC
    """
    return fetch_all(query)


def update_model_name(model_id, name):
    """Update saved model name."""

    query = """
        UPDATE models
        SET name = ?
        WHERE id = ?
    """

    return execute_query(query, (name, model_id))


def delete_model(model_id):
    """Delete model information from database."""

    query = """
        DELETE FROM models
        WHERE id = ?
    """

    return execute_query(query, (model_id,))
