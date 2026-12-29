
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "model_lab.db"


def _ensure_column(connection, table_name, column_name, definition):
    columns = {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table_name})")
    }
    if column_name not in columns:
        connection.execute(
            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}"
        )


def _migrate_database(connection):
    _ensure_column(
        connection,
        "experiments",
        "source_experiment_id",
        "TEXT",
    )
    _ensure_column(
        connection,
        "experiments",
        "parameters_json",
        "TEXT NOT NULL DEFAULT '{}'",
    )
    _ensure_column(
        connection,
        "experiments",
        "metrics_json",
        "TEXT NOT NULL DEFAULT '{}'",
    )
    _ensure_column(
        connection,
        "models",
        "source_experiment_id",
        "TEXT",
    )
    _deduplicate_legacy_rows(connection)
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_datasets_file_path "
        "ON datasets(file_path)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_experiments_source_id "
        "ON experiments(source_experiment_id) "
        "WHERE source_experiment_id IS NOT NULL"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_models_source_experiment "
        "ON models(source_experiment_id) "
        "WHERE source_experiment_id IS NOT NULL"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_evaluations_model_metric "
        "ON evaluations(model_id, metric_name)"
    )


def _deduplicate_legacy_rows(connection):
    """Normalize legacy rows before adding uniqueness constraints."""
    duplicate_datasets = connection.execute(
        """
        SELECT file_path, MIN(id) AS keep_id
        FROM datasets
        GROUP BY file_path
        HAVING COUNT(*) > 1
        """
    ).fetchall()
    for duplicate in duplicate_datasets:
        rows = connection.execute(
            "SELECT id, target_column FROM datasets "
            "WHERE file_path = ? ORDER BY id",
            (duplicate["file_path"],),
        ).fetchall()
        keep_id = duplicate["keep_id"]
        target_column = next(
            (row["target_column"] for row in reversed(rows) if row["target_column"]),
            None,
        )
        if target_column:
            connection.execute(
                "UPDATE datasets SET target_column = ? WHERE id = ? "
                "AND target_column IS NULL",
                (target_column, keep_id),
            )
        duplicate_ids = [row["id"] for row in rows if row["id"] != keep_id]
        for duplicate_id in duplicate_ids:
            connection.execute(
                "UPDATE experiments SET dataset_id = ? WHERE dataset_id = ?",
                (keep_id, duplicate_id),
            )
            connection.execute("DELETE FROM datasets WHERE id = ?", (duplicate_id,))

    duplicate_models = connection.execute(
        """
        SELECT source_experiment_id, MIN(id) AS keep_id
        FROM models
        WHERE source_experiment_id IS NOT NULL
        GROUP BY source_experiment_id
        HAVING COUNT(*) > 1
        """
    ).fetchall()
    for duplicate in duplicate_models:
        keep_id = duplicate["keep_id"]
        rows = connection.execute(
            "SELECT id FROM models WHERE source_experiment_id = ? AND id != ?",
            (duplicate["source_experiment_id"], keep_id),
        ).fetchall()
        for row in rows:
            duplicate_id = row["id"]
            connection.execute(
                """
                INSERT OR IGNORE INTO evaluations (model_id, metric_name, metric_value)
                SELECT ?, metric_name, metric_value
                FROM evaluations WHERE model_id = ?
                """,
                (keep_id, duplicate_id),
            )
            connection.execute(
                "UPDATE predictions SET model_id = ? WHERE model_id = ?",
                (keep_id, duplicate_id),
            )
            connection.execute(
                "DELETE FROM evaluations WHERE model_id = ?",
                (duplicate_id,),
            )
            connection.execute("DELETE FROM models WHERE id = ?", (duplicate_id,))

    duplicate_experiments = connection.execute(
        """
        SELECT source_experiment_id, MIN(id) AS keep_id
        FROM experiments
        WHERE source_experiment_id IS NOT NULL
        GROUP BY source_experiment_id
        HAVING COUNT(*) > 1
        """
    ).fetchall()
    for duplicate in duplicate_experiments:
        keep_id = duplicate["keep_id"]
        rows = connection.execute(
            "SELECT id FROM experiments WHERE source_experiment_id = ? AND id != ?",
            (duplicate["source_experiment_id"], keep_id),
        ).fetchall()
        for row in rows:
            connection.execute(
                "UPDATE models SET experiment_id = ? WHERE experiment_id = ?",
                (keep_id, row["id"]),
            )
            connection.execute("DELETE FROM experiments WHERE id = ?", (row["id"],))

    connection.execute(
        """
        DELETE FROM evaluations
        WHERE id NOT IN (
            SELECT MIN(id) FROM evaluations GROUP BY model_id, metric_name
        )
        """
    )


def get_connection():
    """Create a SQLite database connection."""
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    # Enable foreign key constraints
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():
    """Create database tables from schema.sql."""
    schema_path = DATABASE_DIR / "schema.sql"

    if not schema_path.exists():
        raise FileNotFoundError(
            f"Database schema not found: {schema_path}"
        )

    connection = get_connection()

    try:
        with open(schema_path, "r", encoding="utf-8") as file:
            connection.executescript(file.read())

        _migrate_database(connection)
        connection.commit()

    finally:
        connection.close()


def execute_query(query, parameters=()):
    """Execute INSERT, UPDATE or DELETE queries."""
    connection = get_connection()

    try:
        cursor = connection.execute(query, parameters)
        connection.commit()

        return {
            "lastrowid": cursor.lastrowid,
            "rowcount": cursor.rowcount
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def fetch_one(query, parameters=()):
    """Fetch a single database record."""
    connection = get_connection()

    try:
        cursor = connection.execute(query, parameters)
        return cursor.fetchone()

    finally:
        connection.close()


def fetch_all(query, parameters=()):
    """Fetch all matching database records."""
    connection = get_connection()

    try:
        cursor = connection.execute(query, parameters)
        return cursor.fetchall()

    finally:
        connection.close()
