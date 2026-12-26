# ModelLab — System Architecture

## 1. Architecture Overview

ModelLab follows a modular, Python-first architecture. The user interface should coordinate user interactions, while the ML Engine should contain reusable data and machine learning logic.

The architecture described here is the intended design. Components marked as planned must not be treated as implemented.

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
|             Results and Artifacts           |
| Metrics / Reports / Saved Models            |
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

The frontend should not contain the core implementation of ML algorithms.

### 3.2 ML Engine

The `ml_engine/` package is intended to hold reusable machine learning functionality.

| Module | Responsibility |
|---|---|
| `dataset/` | Dataset loading, inspection and validation |
| `analysis/` | Exploratory data analysis |
| `preprocessing/` | Cleaning and feature transformations |
| `training/` | Model creation and training |
| `evaluation/` | Metrics and evaluation reports |

### 3.3 Future Supporting Components

These are architectural extension points, not current implementation claims.

- Experiment tracking: MLflow or a lightweight local implementation.
- API layer: FastAPI, if independent API access becomes necessary.
- Metadata storage: MongoDB, if persistent structured metadata is needed.
- Artifact storage: local filesystem initially; object storage later if required.
- Data versioning: DVC when dataset versioning becomes necessary.

## 4. Intended Data Flow

1. A user selects or uploads a dataset.
2. The dataset layer loads the data and checks its structure.
3. The analysis layer generates descriptive information and visualizations.
4. The user selects a target and preprocessing options.
5. The preprocessing layer prepares the features and target.
6. The training layer fits a selected algorithm.
7. The evaluation layer calculates appropriate metrics.
8. Results and model artifacts are presented or saved.

This workflow describes the intended system behavior. Each step becomes available only after its corresponding module is implemented and integrated.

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

The Streamlit frontend has been reported as complete. The `ml_engine` directory structure exists, but the ML functionality is still being developed. Do not draw the architecture as a fully integrated running pipeline until integration tests confirm it.

---

**Document status:** Intended architecture  
**Last updated:** 2026-12-26
