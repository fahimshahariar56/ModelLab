 
<p align="center">
  <img src="frontend/assets/model-lab-banner.png" alt="ModelLab — Explore. Experiment. Evaluate." width="100%">
</p>

<h1 align="center">ModelLab</h1>

<p align="center">
  <strong>A Modular Machine Learning Experimentation Platform</strong>
</p>

<p align="center">
  Explore. Experiment. Evaluate.
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://pandas.pydata.org/"><img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"></a>
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License">
  <img src="https://img.shields.io/badge/Status-Active%20Development-orange?style=flat-square" alt="Development Status">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#key-capabilities">Capabilities</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

---

## Overview

**ModelLab** is a modular Machine Learning experimentation platform designed to bring essential stages of the machine learning lifecycle into one organized workspace.

Built with Python, Scikit-learn, Pandas, NumPy, and Streamlit, ModelLab combines a dedicated machine learning engine with an interactive dashboard.

It provides reusable components for dataset analysis, preprocessing, model training, evaluation, comparison, hyperparameter optimization, feature importance, and experiment tracking.

Rather than treating machine learning as a black-box process, ModelLab emphasizes understanding the underlying workflow and making experimentation structured, transparent, and reproducible.

### Vision

To build a practical and extensible environment where machine learning workflows can be explored, developed, evaluated, and improved through modular engineering.

### Design Principles

- **Modularity** — Independent components with clearly defined responsibilities.
- **Reusability** — Reusable preprocessing, training, and evaluation pipelines.
- **Transparency** — Understandable workflows and measurable model performance.
- **Separation of Concerns** — UI, ML logic, and data operations remain independent.
- **Experimentation** — Support systematic model comparison and optimization.
- **Extensibility** — A foundation for future Deep Learning and Computer Vision capabilities.

---
## Dashboard Preview

<p align="center">
  <img src="frontend/assets/home.png" width="100%" alt="ModelLab Dashboard">
</p>

<p align="center">
  <em>ModelLab — Interactive Machine Learning Workspace</em>
</p>
---

## Key Capabilities

ModelLab brings together essential tools for practical machine learning experimentation.

### 1. Dataset Management

- CSV dataset loading.
- Dataset structure validation.
- Missing-value detection.
- Duplicate-row detection and removal.
- Dataset summaries and column information.
- Target-column selection.
- Train-test splitting.

### 2. Exploratory Data Analysis

- Dataset overview and statistical summaries.
- Numerical and categorical feature analysis.
- Missing-value analysis.
- Duplicate and data-quality inspection.
- Correlation analysis.
- Column-level profiling.
- Target distribution visualization.

### 3. Data Preprocessing

- Numerical feature transformation.
- Categorical feature encoding.
- Missing-value imputation.
- Standard scaling.
- One-hot encoding.
- Scikit-learn ColumnTransformer integration.
- Reusable preprocessing pipelines.

### 4. Model Training

Support for classification and regression workflows.

**Classification algorithms**

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier
- Extra Trees Classifier
- Support Vector Classifier
- K-Nearest Neighbors
- Gaussian Naive Bayes

**Regression algorithms**

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor
- Support Vector Regressor
- K-Nearest Neighbors Regressor

### 5. Model Evaluation

**Classification metrics**

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

**Regression metrics**

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 6. Model Optimization

- Grid Search hyperparameter tuning.
- Cross-validation.
- Model parameter configuration.
- Automated model selection.
- Performance comparison.

### 7. Model Interpretability

- Built-in feature importance.
- Permutation feature importance.
- Feature importance visualization.
- Correlation analysis.
- Train-test performance comparison.

### 8. Experiment Tracking & Persistence

- Experiment metadata storage.
- Model parameter logging.
- Evaluation metric tracking.
- Model persistence using Joblib.
- Saved model management.
- Model loading and prediction.

---

## Machine Learning Workflow

ModelLab follows a structured machine learning lifecycle.

```mermaid
flowchart TD
    A["Dataset Input"] --> B["Data Loading"]
    B --> C["Data Validation"]
    C --> D["Exploratory Data Analysis"]
    D --> E["Data Preparation"]
    E --> F["Feature Preprocessing"]
    F --> G["Train-Test Split"]
    G --> H["Model Selection"]
    H --> I["Model Training"]
    I --> J["Model Evaluation"]
    J --> K["Model Optimization"]
    K --> L["Experiment Tracking"]
    L --> M["Model Persistence"]
    M --> N["Prediction & Insights"]
```

Each stage is designed as an independent component so that the workflow can be extended without tightly coupling the entire application.

---

## Architecture

ModelLab uses a layered architecture to separate the presentation layer from the machine learning implementation.

```mermaid
flowchart TB
    U["User"]
    UI["Streamlit Dashboard"]

    subgraph APP["Application Layer"]
        NAV["Navigation & Pages"]
        SERVICE["ML Service Layer"]
    end

    subgraph ENGINE["Machine Learning Engine"]
        DATA["Dataset Management"]
        ANALYSIS["Data Analysis"]
        PRE["Preprocessing"]
        TRAIN["Training"]
        EVAL["Evaluation"]
        TRACK["Experiment Tracking"]
    end

    STORAGE["SQLite Metadata + Local Artifacts"]
    RESULT["Reports, Metrics & Predictions"]

    U --> UI
    UI --> NAV
    NAV --> SERVICE
    SERVICE --> DATA
    SERVICE --> ANALYSIS
    SERVICE --> PRE
    SERVICE --> TRAIN
    SERVICE --> EVAL
    TRAIN --> TRACK
    TRAIN --> STORAGE
    TRACK --> STORAGE
    EVAL --> RESULT
    ANALYSIS --> RESULT
    RESULT --> UI
```

### Architectural Layers

| Layer | Responsibility |
|---|---|
| Frontend | User interface, navigation, and interaction |
| Service Layer | Connects dashboard operations to ML components |
| Dataset Layer | Loading, validation, and preparation |
| Analysis Layer | Data inspection and visualization |
| Preprocessing Layer | Feature transformation |
| Training Layer | Model creation, training, tuning, and persistence |
| Evaluation Layer | Performance metrics and model comparison |
| Storage Layer | SQLite metadata, local datasets, models, and experiment history |

### Project Structure

```text
ModelLab/
│
├── frontend/
│   ├── main.py
│   ├── pages/
│   ├── components/
│   ├── services/
│   │   └── ml_service.py
│   └── assets/
│       └── model-lab-banner.png
│
├── ml_engine/
│   │
│   ├── analysis/
│   │   ├── dataset_analysis.py
│   │   ├── data_validation.py
│   │   ├── feature_importance.py
│   │   ├── permutation.py
│   │   ├── model_validation.py
│   │   ├── visualization.py
│   │   └── report.py
│   │
│   ├── dataset/
│   │   ├── dataset.py
│   │   ├── split.py
│   │   └── pipeline.py
│   │
│   ├── preprocessing/
│   │   ├── encoding.py
│   │   ├── scaling.py
│   │   └── transformer.py
│   │
│   ├── training/
│   │   ├── trainer.py
│   │   ├── model_selector.py
│   │   ├── classification_pipeline.py
│   │   ├── regression_pipeline.py
│   │   ├── auto_trainer.py
│   │   ├── tuning.py
│   │   ├── persistence.py
│   │   ├── predictor.py
│   │   ├── registry.py
│   │   └── experiment_tracker.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       ├── comparison.py
│       ├── cross_validation.py
│       └── visualization.py
│
├── datasets/
│   └── model_lab_demo_dataset.csv
│
├── database/
│   ├── schema.sql
│   ├── connection.py
│   └── *_repository.py
│
├── artifacts/
│   ├── experiments/
│   ├── models/
│   └── uploads/
│
├── experiments/
│
├── notebooks/
├── docs/
├── tests/
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

*The structure above describes the main application modules. Additional files and subdirectories may exist.*

---

## Technology Stack

| Technology | Role |
|---|---|
| Python | Core development language |
| Streamlit | Interactive dashboard |
| Scikit-learn | Machine learning algorithms and pipelines |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| Git | Version control |
| GitHub | Source code hosting and collaboration |

---

## Installation

### Prerequisites

Before getting started, ensure that you have:

- Python 3.10 or newer
- Git
- pip
- A terminal or command-line environment

### 1. Clone the repository

```bash
git clone https://github.com/fahimshahariar56/ModelLab.git
cd ModelLab
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
```

**Linux / macOS**

```bash
python3 -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch ModelLab

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/main.py
```

Streamlit will provide a local URL in your terminal.

Open that URL in your browser to access the dashboard.

---

## Usage

### Dashboard Workflow

The typical workflow inside ModelLab is:

1. Open the dashboard.
2. Upload a CSV dataset.
3. Explore dataset statistics and quality.
4. Select the target column.
5. Configure the machine learning task.
6. Choose an algorithm and training parameters.
7. Train the model.
8. Review evaluation metrics.
9. Compare model performance.
10. Save and manage trained models.

Uploads are stored under `datasets/uploads/`; saved model artifacts and JSON-compatible
experiment history are stored under `artifacts/`. SQLite stores dataset, experiment,
model, evaluation, and prediction metadata in `database/model_lab.db`. The database is
created automatically on launch and is intentionally ignored by Git.

The Experiment History section in Settings deletes history records without deleting
saved model artifacts. The Saved Models page supports single-row and CSV batch
predictions; prediction requests are recorded in SQLite.

### Supported Learning Tasks

| Task | Description |
|---|---|
| Classification | Predict discrete class labels |
| Regression | Predict continuous numerical values |

### Example Dataset

A small demonstration dataset is included:

`datasets/model_lab_demo_dataset.csv`

It contains example demographic and purchasing information that can be used to explore the initial workflow.

---

## Model Evaluation & Analysis

ModelLab uses task-specific metrics to assess model performance.

### Classification

| Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify positive samples |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Distribution of correct and incorrect predictions |

### Regression

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Average squared prediction error |
| RMSE | Error magnitude in the target's unit |
| R² | Explained variance score |

### Model Interpretability

Feature importance and permutation importance help investigate which input features contribute most to model predictions.

These tools support model analysis; they do not automatically establish causation.

---

## Experiment Management

ModelLab includes components for organizing machine learning experiments.

Experiment records can contain:

- Experiment identifier
- Timestamp
- Model name and task type
- Dataset information
- Training parameters
- Evaluation metrics
- Saved model path

Experiment history remains in the existing JSON format for compatibility and is
synchronized idempotently into SQLite for the dashboard's database-backed views.
Existing history at `frontend/artifacts/experiments/experiments.json` is read when the
project-level history file does not yet exist.

---

## Model Persistence

Trained models can be serialized using Joblib and stored locally.

The persistence layer supports:

- Saving trained models.
- Loading previously saved models.
- Reusing models for prediction.
- Maintaining model metadata through the registry.

**Important:** Only load serialized model files from trusted sources.

---

## Development & Testing

ModelLab is organized into independent modules to make development and maintenance easier.

The `tests/` directory contains scripts for testing individual components and integrated workflows.

Run tests from the project root:

```powershell
python -m pytest
```

Individual test modules can also be executed separately.

---

## Development Philosophy

ModelLab is built around a learning-oriented engineering philosophy.

**Understand before implementing.**

Machine learning is more than selecting an algorithm and calling `.fit()`. A useful workflow requires understanding the dataset, mathematical assumptions, preprocessing decisions, evaluation methods, and limitations.

The project prioritizes:

- Fundamental understanding of ML concepts.
- Modular software architecture.
- Reusable engineering components.
- Clear separation of responsibilities.
- Meaningful evaluation.
- Experiment-driven improvement.
- Continuous learning and documentation.

---

## Roadmap

ModelLab is actively evolving. The following roadmap outlines its planned development direction.

### Core Platform

- [x] Initial project structure
- [x] Modular ML engine
- [x] Streamlit dashboard foundation
- [x] Dataset loading and validation
- [x] Reusable preprocessing components
- [x] Classification and regression pipelines
- [x] Model evaluation metrics
- [x] Model persistence
- [x] Hyperparameter tuning components
- [x] Experiment tracking foundation
- [x] Feature importance analysis
- [x] Frontend service integration

### Platform Improvements

- [ ] Comprehensive end-to-end validation
- [ ] Advanced dataset profiling
- [ ] Improved multiclass evaluation support
- [ ] Advanced model interpretability
- [ ] Expanded report export functionality
- [ ] Improved experiment management
- [ ] Stable public release

### Future Research & Development

- [ ] Deep Learning workflows
- [ ] Neural Network experimentation
- [ ] Computer Vision pipelines
- [ ] Advanced model optimization
- [ ] More comprehensive experiment visualization

*Roadmap items represent development goals, not guaranteed release dates.*

---

## Contributing

Contributions, suggestions, and constructive feedback are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Keep changes modular and focused.
5. Add or update relevant tests.
6. Submit a Pull Request with a clear description.

For substantial changes, consider opening an issue first to discuss the proposed implementation.

---

## License

ModelLab is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for the full license text.

---

## Author

<p align="center">
  <strong>Shahariar Ahammad Fahim</strong>
  <br>
  Computer Science & Engineering Student
  <br>
  Machine Learning · Deep Learning · Artificial Intelligence
  <br><br>
  <a href="https://github.com/fahimshahariar56">
    <img src="https://img.shields.io/badge/GitHub-fahimshahariar56-181717?style=for-the-badge&logo=github" alt="GitHub Profile">
  </a>
</p>

---

<p align="center">
  <strong>ModelLab</strong>
  <br>
  Explore. Experiment. Evaluate.
  <br><br>
  <em>Building intelligence through understanding and experimentation.</em>
  <br><br>
  © 2026 Shahariar Ahammad Fahim
</p>
