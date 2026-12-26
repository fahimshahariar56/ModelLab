# ModelLab — Model Training

## 1. Purpose

This document defines the intended model training workflow for ModelLab. The first implementation should focus on reliable Scikit-learn models before introducing deep learning frameworks.

## 2. Initial Problem Types

### Regression

Regression predicts a continuous numerical value.

Potential algorithms:
- Linear Regression.
- Ridge Regression.
- Lasso Regression.
- Decision Tree Regressor.
- Random Forest Regressor.

### Classification

Classification predicts a class or category.

Potential algorithms:
- Logistic Regression.
- K-Nearest Neighbors.
- Decision Tree Classifier.
- Random Forest Classifier.
- Support Vector Machine.

These algorithms are planned candidates, not a claim that they are already available in the application.

## 3. Intended Training Workflow

1. Select a validated dataset.
2. Select the target column.
3. Determine the problem type.
4. Select feature columns.
5. Configure preprocessing.
6. Create training and test partitions.
7. Select an algorithm.
8. Configure hyperparameters.
9. Fit the model using training data.
10. Evaluate using appropriate data.
11. Save the model and experiment configuration when supported.

## 4. Training Configuration

A training run should record:

| Field | Description |
|---|---|
| Experiment ID | Unique identifier for the run |
| Dataset | Dataset name or identifier |
| Target | Target column |
| Features | Selected input columns |
| Problem type | Regression or classification |
| Algorithm | Model class or name |
| Hyperparameters | Model configuration |
| Preprocessing | Transformation configuration |
| Random seed | Reproducibility setting |
| Timestamp | Training time |
| Artifact path | Saved model location, if available |

## 5. Baseline First

Start with a simple baseline model. A baseline helps determine whether more complex models provide meaningful improvement.

Compare models using the same data split and consistent preprocessing rules.

## 6. Reproducibility

- Set and record random seeds where applicable.
- Record library versions.
- Preserve training configuration.
- Avoid changing the test set based on model results.
- Save the fitted preprocessing pipeline together with the model when appropriate.

## 7. Hyperparameter Optimization

Possible future approaches:
- Manual search.
- GridSearchCV.
- RandomizedSearchCV.
- Optuna.

Optimization should use training data and cross-validation. The final test set should be reserved for final evaluation.

## 8. Deep Learning Direction

PyTorch may be introduced after the Scikit-learn workflow is stable. Neural networks, GPU training and deep learning experiment management are outside the initial implementation scope.

## 9. Implementation Status

The training module is planned. No algorithm should be advertised as usable through ModelLab until its training path, validation, error handling and tests are complete.

---

**Document status:** Training design  
**Last updated:** 2026-12-26
