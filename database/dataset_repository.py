
from database.connection import execute_query, fetch_one, fetch_all


def get_dataset_by_path(file_path):
    """Find a dataset using its stored file path."""

    query = """
        SELECT *
        FROM datasets
        WHERE file_path = ?
        LIMIT 1
    """

    return fetch_one(query, (str(file_path),))


def get_dataset_by_name(name):
    """Find the most recently registered dataset with this display name."""
    return fetch_one(
        """
        SELECT *
        FROM datasets
        WHERE name = ?
        ORDER BY created_at DESC, id DESC
        LIMIT 1
        """,
        (str(name),),
    )



def create_dataset(
    name,
    file_path,
    file_type="csv",
    rows_count=0,
    columns_count=0,
    target_column=None
):
    """Insert or refresh a dataset row, keyed by its stored path."""

    query = """
        INSERT INTO datasets (
            name,
            file_path,
            file_type,
            rows_count,
            columns_count,
            target_column
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_path) DO UPDATE SET
            name = excluded.name,
            file_type = excluded.file_type,
            rows_count = excluded.rows_count,
            columns_count = excluded.columns_count
    """

    execute_query(
        query,
        (
            name,
            str(file_path),
            file_type,
            rows_count,
            columns_count,
            target_column
        )
    )
    return get_dataset_by_path(file_path)


def get_dataset(dataset_id):
    """Get a dataset by ID."""

    query = """
        SELECT *
        FROM datasets
        WHERE id = ?
    """

    return fetch_one(query, (dataset_id,))


def get_all_datasets():
    """Get all saved datasets."""

    query = """
        SELECT *
        FROM datasets
        ORDER BY created_at DESC
    """

    return fetch_all(query)


def update_dataset_target(dataset_id, target_column):
    """Update dataset target column."""

    query = """
        UPDATE datasets
        SET target_column = ?
        WHERE id = ?
    """

    return execute_query(query, (target_column, dataset_id))


def delete_dataset(dataset_id):
    """Delete a dataset record."""

    query = """
        DELETE FROM datasets
        WHERE id = ?
    """

    return execute_query(query, (dataset_id,))
