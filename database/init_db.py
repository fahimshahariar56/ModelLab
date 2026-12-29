
from database.connection import initialize_database, DATABASE_PATH


def setup_database():
    """Initialize ModelLab database."""

    initialize_database()

    return DATABASE_PATH


if __name__ == "__main__":
    database_path = setup_database()

    print("ModelLab database initialized successfully!")
    print(f"Database location: {database_path}")
