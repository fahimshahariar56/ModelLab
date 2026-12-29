# ModelLab — Project Overview

> A Python-first platform for machine learning experimentation and model development.

## 1. Introduction

ModelLab is a modular Python application for CSV data analysis, Scikit-learn
classification/regression, evaluation, comparison, and local experiment management.

The project is being developed as a learning and portfolio project. It emphasizes practical ML knowledge, clean software architecture, reproducibility, and maintainable Python code.

## 2. Vision

Make common machine learning workflows easier to organize, understand, reproduce, and compare through one integrated workspace.

## 3. Core Objectives

- Organize and inspect tabular datasets.
- Support data validation and exploratory data analysis (EDA).
- Provide reusable data preprocessing workflows.
- Train and evaluate multiple machine learning algorithms.
- Compare model performance using appropriate metrics.
- Track experiment configurations and results.
- Provide a clear interface for interacting with the ML workflow.
- Build a foundation for future MLOps capabilities.

## 4. Intended Users

- Students learning machine learning.
- Developers experimenting with ML algorithms.
- Beginners who want to understand an end-to-end ML workflow.
- Developers building and comparing baseline models.

## 5. Current Capabilities

| Area | Capability |
|---|---|
| Dataset management | Upload and reload CSVs, validate, profile, and register datasets |
| EDA | Statistics, data-quality checks, distributions, and correlations |
| Preprocessing | Imputation, one-hot encoding, and numerical scaling in model pipelines |
| Training | Configurable classification/regression and multi-model training |
| Evaluation | Held-out metrics, classification report, confusion matrix, and optional cross-validation |
| Experiments | JSON history with idempotent SQLite synchronization and comparison |
| Model artifacts | Joblib persistence, download, loading, and prediction |
| Prediction history | Persist model prediction inputs and outputs in SQLite |

## 6. Technology Direction

| Area | Technology |
|---|---|
| Main language | Python |
| User interface | Streamlit |
| Numerical computing | NumPy |
| Data processing | Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Future gradient boosting | XGBoost |
| Future deep learning | PyTorch |
| Testing | Pytest |
| Version control | Git and GitHub |

FastAPI, MongoDB, MLflow, DVC, Docker and GitHub Actions are possible later additions. They should be introduced only when the project needs them.

## 7. Current Development Status

The core local workflow is integrated. The database is local SQLite and is initialized
automatically by the Streamlit entry point. The experiment JSON format remains
available for compatibility.

| Component | Status |
|---|---|
| Streamlit frontend | Integrated pages for upload, analysis, training, evaluation, comparison, and models |
| Dataset processing | CSV loading, validation, profiles, and train/test preparation |
| Preprocessing | Numeric imputation/scaling and categorical imputation/one-hot encoding |
| Training/evaluation | Classification and regression, metrics, tuning, and cross-validation |
| Persistence | SQLite metadata, local Joblib artifacts, and JSON experiment history |
| Tests | Pytest suite under `tests/`; run with `python -m pytest` |

## 8. Development Principles

1. Keep machine learning logic independent of the user interface.
2. Prefer readable, modular Python code.
3. Build one feature at a time.
4. Validate inputs and handle errors explicitly.
5. Avoid data leakage during preprocessing and evaluation.
6. Make experiments reproducible where possible.
7. Test important functionality before marking it complete.
8. Do not add infrastructure before it is needed.

## 9. Scope and Limitations

ModelLab is not currently presented as a production-ready AutoML or cloud MLOps service. Advanced capabilities such as distributed training, GPU orchestration, automated deployment and model monitoring are future possibilities.

## 10. Success Criteria

The first complete version should allow a user to move through a documented workflow: load a dataset, inspect it, prepare the data, train a model, evaluate it, and review the results.

---

**Document status:** Current project overview
**Last updated:** 2026-12-29
