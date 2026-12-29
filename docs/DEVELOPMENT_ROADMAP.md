# ModelLab — Development Roadmap

## 1. Purpose

This roadmap describes a staged path from the current frontend and project skeleton to a portfolio-ready machine learning engineering platform.

It is a planning document, not a claim that the listed work has already been completed.

## 2. Current Baseline

The local application includes CSV management and analysis, model training and
evaluation, model comparison, Joblib persistence, JSON experiment history, and
SQLite-backed dataset/model/prediction metadata. Remaining work below is roadmap
work rather than a description of missing core workflow integration.

## 3. Development Phases

### Phase 1 — Project Foundation

- [x] Create initial Streamlit frontend.
- [x] Create ML Engine directory structure.
- [ ] Add package initialization files where needed.
- [ ] Define coding conventions and dependency management.
- [ ] Add basic test structure.
- [ ] Establish logging and error-handling conventions.

### Phase 2 — Dataset Module

- [x] Implement CSV dataset loading.
- [x] Validate CSV data and target inputs.
- [ ] Inspect rows, columns and data types.
- [ ] Detect missing values and duplicate rows.
- [ ] Add tests for valid and invalid datasets.

**Deliverable:** A reusable dataset module.

### Phase 3 — Exploratory Data Analysis

- [x] Generate descriptive statistics.
- [x] Summarize missing values.
- [x] Analyze numerical and categorical columns.
- [x] Generate correlation information.
- [x] Create data-analysis visualizations.
- [ ] Test analysis functions.

**Deliverable:** A reusable EDA module.

### Phase 4 — Preprocessing

- [x] Impute missing values in the training pipeline.
- [x] Remove duplicate records for training.
- [x] One-hot encode categorical features.
- [x] Standard-scale numerical features.
- [ ] Implement train-test splitting.
- [ ] Build Scikit-learn Pipelines and ColumnTransformers.
- [ ] Add leakage-prevention tests.

**Deliverable:** A reusable preprocessing pipeline.

### Phase 5 — Model Training

- [x] Implement regression and classification workflows.
- [x] Support configurable training parameters.
- [x] Record model configuration and random seeds.
- [x] Save fitted models and preprocessing pipelines.
- [ ] Add training tests.

**Deliverable:** A reusable model training module.

### Phase 6 — Model Evaluation

- [x] Implement regression and classification metrics.
- [x] Generate evaluation reports.
- [x] Add confusion matrix and held-out prediction views.
- [x] Compare compatible model runs.
- [ ] Add evaluation tests.

**Deliverable:** A model evaluation module.

### Phase 7 — Frontend Integration

- [x] Connect UI controls to dataset functions.
- [x] Display dataset profiles and EDA.
- [x] Connect model training.
- [x] Display evaluation results.
- [x] Handle errors and loading states.
- [ ] Test complete user workflows.

**Deliverable:** An integrated ModelLab MVP.

### Phase 8 — Experiment Management

- [x] Define experiment metadata.
- [x] Store training configurations and metrics.
- [x] Compare experiments.
- [x] Synchronize JSON history with SQLite.
- [ ] Track artifact locations.
- [ ] Evaluate MLflow integration when useful.

**Deliverable:** Reproducible experiment records.

### Phase 9 — Advanced ML and MLOps

Consider these only after the core workflow is stable:
- Hyperparameter optimization with Optuna.
- Model registry and versioning.
- Prediction API with FastAPI.
- Docker packaging.
- Data and model versioning with DVC.
- Model monitoring and drift detection.
- PyTorch-based deep learning support.

## 4. Definition of Done

A feature is complete only when:
1. Its purpose and expected behavior are clear.
2. The implementation is integrated into the correct module.
3. Valid and invalid inputs are handled.
4. Relevant tests pass.
5. Documentation is updated.
6. The UI or API integration works, if applicable.

## 5. Suggested Milestones

| Milestone | Outcome |
|---|---|
| M1 | Dataset loading and validation |
| M2 | EDA workflow |
| M3 | Preprocessing pipeline |
| M4 | Regression and classification training |
| M5 | Evaluation and comparison |
| M6 | Integrated MVP |
| M7 | Experiment tracking |
| M8 | Advanced MLOps extensions |

## 6. Project Maintenance

After each meaningful feature:
- Run relevant tests.
- Update documentation.
- Review dependencies.
- Commit focused changes with meaningful messages.
- Keep generated datasets, model binaries and secrets out of Git unless intentionally managed.

---

**Document status:** Living roadmap  
**Last updated:** 2026-12-29
