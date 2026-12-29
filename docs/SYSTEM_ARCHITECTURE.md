# ModelLab — System Architecture

## 1. Architecture Overview

ModelLab uses a modular Python architecture: Streamlit coordinates user interactions,
the ML Engine implements reusable data and model workflows, and a service layer joins
the UI to the engine and local persistence.

## 2. High-Level Architecture

```text
+-----------------------------+
|       Streamlit UI          |
| Dataset / EDA / Training    |
+--------------+--------------+
               |
               v
+-----------------------------+
|       Application Flow      |
| Input handling and control  |
+--------------+--------------+
               |
               v
+---------------------------------------------+
|                 ML Engine                   |
|                                             |
|  Dataset -> Analysis -> Preprocessing       |
|                         |                   |
|                         v                   |
|                Model Training               |
|                         |                   |
|                         v                   |
|                Model Evaluation             |
+-------------------------+-------------------+
                          |
                          v
+---------------------------------------------+
|        SQLite + Local Artifacts             |
| Datasets / Experiments / Models / Metrics    |
+---------------------------------------------+
```

## 3. Repository-Level Components

### 3.1 Frontend

**Technology:** Streamlit

Responsibilities:
- Render the application interface.
- Collect user input.
- Display dataset information and visualizations.
- Provide controls for future preprocessing and training workflows.
- Present model evaluation results.

The frontend delegates machine-learning operations to
`frontend/services/ml_service.py`.

### 3.2 ML Engine

The `ml_engine/` package holds reusable machine-learning functionality.

| Module | Responsibility |
|---|---|
| `dataset/` | Dataset loading, inspection, validation, and splits |
| `analysis/` | Exploratory data analysis and model interpretation |
| `preprocessing/` | Imputation, scaling, and categorical encoding |
| `training/` | Classification/regression, tuning, persistence, and JSON history |
| `evaluation/` | Metrics, cross-validation, and model comparison |

### 3.3 Local Persistence

`database/connection.py` initializes and migrates `database/model_lab.db` using
`database/schema.sql`. Repository modules persist dataset, experiment, model,
evaluation, and prediction rows. The JSON experiment tracker remains compatible with
existing history and is mirrored idempotently to SQLite. Joblib model files and
uploaded CSVs remain on disk; SQLite stores their paths and metadata.

Dataset and model paths are validated against their respective project storage roots
before loading. The database and generated artifacts are excluded from Git.

## 4. Intended Data Flow

1. A user selects or uploads a dataset.
2. The dataset layer loads the data and checks its structure.
3. The analysis layer generates descriptive information and visualizations.
4. The user selects a target and preprocessing options.
5. The preprocessing layer prepares the features and target.
6. The training layer fits a selected algorithm.
7. The evaluation layer calculates appropriate metrics.
8. Results and model artifacts are presented or saved.

The Streamlit pages use the service layer for upload/reload, analysis, training,
evaluation, comparison, model management, and prediction. Saved experiments continue
to use the established JSON history shape while SQLite supports relational queries
and prediction history.

## 5. Design Principles

- **Separation of concerns:** UI code and ML logic remain separate.
- **Modularity:** Each package has a focused responsibility.
- **Reusability:** Core ML functions should work outside Streamlit.
- **Reproducibility:** Record random seeds and important configurations.
- **Validation:** Validate data and user configurations before expensive operations.
- **Extensibility:** New algorithms should fit into existing interfaces without rewriting unrelated modules.

## 6. Error Handling

Expected error categories include:
- Unsupported file format.
- Empty dataset.
- Invalid or duplicate column names.
- Missing target column.
- Invalid preprocessing configuration.
- Incompatible model input.
- Training or evaluation failure.

Errors should be understandable to users and sufficiently detailed in developer logs.

## 7. Current Architecture Status

The UI, service, ML Engine, and local repositories are integrated. The workflow is
intended for local single-workspace use; SQLite and filesystem artifacts are not a
multi-user or distributed storage service.

---

**Document status:** Implemented local architecture
**Last updated:** 2026-12-29
