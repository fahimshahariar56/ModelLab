# ModelLab — Development Roadmap

## 1. Purpose

This roadmap describes a staged path from the current frontend and project skeleton to a portfolio-ready machine learning engineering platform.

It is a planning document, not a claim that the listed work has already been completed.

## 2. Current Baseline

Based on the latest available project updates:
- Streamlit frontend: reported complete.
- `ml_engine/` package directories: created.
- `ml_engine/dataset/dataset.py`: present but empty.
- Core ML workflows: not yet implemented.

Update this baseline after inspecting and testing the repository.

## 3. Development Phases

### Phase 1 — Project Foundation

- [x] Create initial Streamlit frontend.
- [x] Create ML Engine directory structure.
- [ ] Add package initialization files where needed.
- [ ] Define coding conventions and dependency management.
- [ ] Add basic test structure.
- [ ] Establish logging and error-handling conventions.

### Phase 2 — Dataset Module

- [ ] Implement dataset loading.
- [ ] Validate supported file formats.
- [ ] Inspect rows, columns and data types.
- [ ] Detect missing values and duplicate rows.
- [ ] Add tests for valid and invalid datasets.

**Deliverable:** A reusable dataset module.

### Phase 3 — Exploratory Data Analysis

- [ ] Generate descriptive statistics.
- [ ] Summarize missing values.
- [ ] Analyze numerical and categorical columns.
- [ ] Generate correlation information.
- [ ] Create useful visualizations.
- [ ] Test analysis functions.

**Deliverable:** A reusable EDA module.

### Phase 4 — Preprocessing

- [ ] Handle missing values.
- [ ] Handle duplicate records.
- [ ] Encode categorical features.
- [ ] Scale numerical features when needed.
- [ ] Implement train-test splitting.
- [ ] Build Scikit-learn Pipelines and ColumnTransformers.
- [ ] Add leakage-prevention tests.

**Deliverable:** A reusable preprocessing pipeline.

### Phase 5 — Model Training

- [ ] Implement regression baselines.
- [ ] Implement classification baselines.
- [ ] Support configurable training parameters.
- [ ] Record model configuration and random seeds.
- [ ] Save fitted models and preprocessing pipelines.
- [ ] Add training tests.

**Deliverable:** A reusable model training module.

### Phase 6 — Model Evaluation

- [ ] Implement regression metrics.
- [ ] Implement classification metrics.
- [ ] Generate evaluation reports.
- [ ] Add confusion matrix and relevant plots.
- [ ] Compare multiple model runs.
- [ ] Add evaluation tests.

**Deliverable:** A model evaluation module.

### Phase 7 — Frontend Integration

- [ ] Connect UI controls to dataset functions.
- [ ] Display dataset profiles and EDA.
- [ ] Connect preprocessing configuration.
- [ ] Connect model training.
- [ ] Display evaluation results.
- [ ] Handle errors and loading states.
- [ ] Test complete user workflows.

**Deliverable:** An integrated ModelLab MVP.

### Phase 8 — Experiment Management

- [ ] Define experiment metadata.
- [ ] Store training configurations and metrics.
- [ ] Compare experiments.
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
**Last updated:** 2026-12-26
