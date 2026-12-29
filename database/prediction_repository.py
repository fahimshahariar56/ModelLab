
import json

from database.connection import execute_query, fetch_one, fetch_all


def create_prediction(model_id, input_data, prediction_result):
    """Save prediction input and output."""

    query = """
        INSERT INTO predictions (
            model_id,
            input_data,
            prediction_result
        )
        VALUES (?, ?, ?)
    """

    return execute_query(
        query,
        (
            model_id,
            json.dumps(input_data, default=str),
            json.dumps(prediction_result, default=str)
        )
    )


def get_prediction(prediction_id):
    """Get a prediction by ID."""

    query = """
        SELECT *
        FROM predictions
        WHERE id = ?
    """

    return fetch_one(query, (prediction_id,))


def get_model_predictions(model_id):
    """Get prediction history for a model."""

    query = """
        SELECT *
        FROM predictions
        WHERE model_id = ?
        ORDER BY created_at DESC
    """

    return fetch_all(query, (model_id,))


def get_all_predictions():
    """Get all prediction history."""

    query = """
        SELECT
            predictions.*,
            models.name AS model_name,
            models.algorithm AS algorithm
        FROM predictions
        LEFT JOIN models
            ON predictions.model_id = models.id
        ORDER BY predictions.created_at DESC
    """

    return fetch_all(query)


def delete_prediction(prediction_id):
    """Delete a prediction record."""

    query = """
        DELETE FROM predictions
        WHERE id = ?
    """

    return execute_query(query, (prediction_id,))

