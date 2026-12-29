# ModelLab — Data Preprocessing

## 1. Purpose

Preprocessing converts raw data into a form suitable for machine learning. ModelLab
builds the transformations into fitted Scikit-learn pipelines so preprocessing is
learned from training data and reused for evaluation and prediction.

## 2. Implemented Workflow

```text
Raw Dataset
    |
    v
Data Validation
    |
    v
Train / Test Split
    |
    v
Fit Preprocessing on Training Data
    |
    v
Transform Training and Test Data
    |
    v
Model Training and Evaluation
```

For cross-validation, preprocessing must be fitted independently within each training fold. Use Scikit-learn Pipelines to reduce leakage risk.

## 3. Implemented Operations

### 3.1 Missing-Value Handling

Numeric features use median imputation and standard scaling. Categorical features use
most-frequent imputation and one-hot encoding with unseen categories ignored.

The strategy should depend on the data and problem. Never assume that dropping all missing rows is always correct.

### 3.2 Duplicate Handling

Duplicate dataset rows are removed before the training split; the source CSV remains
unchanged.

### 3.3 Categorical Encoding

Categorical columns use one-hot encoding. Ordinal encoding is not currently exposed.

Do not assign arbitrary numeric order to nominal categories.

### 3.4 Feature Scaling

Numerical columns use `StandardScaler`.

Scaling requirements depend on the algorithm. Tree-based models generally do not require the same scaling as distance-based or gradient-based models.

### 3.5 Train-Test Split

Support configurable:
- Test size.
- Random seed.
- Stratification for suitable classification tasks.

The test set should remain separate from model selection and preprocessing fitting.

### 3.6 Feature Selection

Future options may include:
- Variance-based filtering.
- Correlation analysis.
- Model-based feature importance.
- Recursive feature elimination.

Feature selection must be performed without using held-out test information.

## 4. Leakage Prevention Rules

1. Split data before fitting preprocessing transformations.
2. Fit imputers, encoders and scalers on training data only.
3. Apply the fitted transformations to validation and test data.
4. Do not use test results to repeatedly tune model decisions.
5. Keep target information out of feature transformations unless a method explicitly requires it and is designed to avoid leakage.

## 5. Recommended Implementation Tools

- Pandas for data inspection and manipulation.
- Scikit-learn `Pipeline`.
- Scikit-learn `ColumnTransformer`.
- Scikit-learn imputers and encoders.

## 6. Reproducibility

Record:
- Selected columns.
- Imputation strategy.
- Encoding strategy.
- Scaling method.
- Split configuration.
- Random seed.
- Preprocessing pipeline configuration.

## 7. Current limits

The UI does not currently expose alternative encoders, scalers, or per-column
preprocessing configuration. Unsupported feature dtypes are rejected by training
pipelines.

---

**Document status:** Implemented pipeline preprocessing
**Last updated:** 2026-12-29
