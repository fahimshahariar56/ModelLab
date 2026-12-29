
-- ==========================================
-- ModelLab Database Schema
-- ==========================================

-- 1. Datasets
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_type TEXT DEFAULT 'csv',
    rows_count INTEGER DEFAULT 0,
    columns_count INTEGER DEFAULT 0,
    target_column TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(file_path)
);

-- 2. Experiments
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    dataset_id INTEGER,
    task_type TEXT,
    algorithm TEXT,
    target_column TEXT,
    status TEXT DEFAULT 'completed',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    source_experiment_id TEXT,
    parameters_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',

    FOREIGN KEY (dataset_id)
        REFERENCES datasets(id)
        ON DELETE SET NULL
);

-- 3. Trained Models
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    model_path TEXT NOT NULL,
    task_type TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    source_experiment_id TEXT,

    FOREIGN KEY (experiment_id)
        REFERENCES experiments(id)
        ON DELETE SET NULL
);

-- 4. Model Evaluations
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (model_id)
        REFERENCES models(id)
        ON DELETE CASCADE,

    UNIQUE(model_id, metric_name)
);

-- 5. Prediction History
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    input_data TEXT NOT NULL,
    prediction_result TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (model_id)
        REFERENCES models(id)
        ON DELETE CASCADE
);

-- ==========================================
-- Indexes
-- ==========================================

CREATE INDEX IF NOT EXISTS idx_experiments_dataset
ON experiments(dataset_id);

CREATE INDEX IF NOT EXISTS idx_models_experiment
ON models(experiment_id);

CREATE INDEX IF NOT EXISTS idx_evaluations_model
ON evaluations(model_id);

CREATE INDEX IF NOT EXISTS idx_predictions_model
ON predictions(model_id);
