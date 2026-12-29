# ModelLab — Model Training

## 1. Purpose

ModelLab trains Scikit-learn classification and regression pipelines from the
Streamlit training page or directly through `ml_engine.training`.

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

The selectable set is defined by `ml_engine/training/model_selector.py`; availability
can differ by task.

## 3. Intended Training Workflow

1. Upload a CSV or load a previously saved dataset.
2. Select the target column.
3. Determine the problem type.
4. Select feature columns.
5. Model pipelines impute/scale numeric values and impute/encode categorical values.
6. Create training and test partitions.
7. Select an algorithm.
8. Configure hyperparameters.
9. Fit the model using training data.
10. Evaluate using appropriate data.
11. Save the fitted pipeline and record experiment configuration and metrics.

## 4. Training Configuration

A training run should record:

| Field | Description |
|---|---|
| Experiment ID | Unique identifier for the run |
| Dataset | Dataset name or identifier |
| Target | Target column |
| Features | All columns except the selected target |
| Problem type | Regression or classification |
| Algorithm | Model class or name |
| Hyperparameters | Model configuration |
| Preprocessing | Fitted pipeline preprocessing steps |
| Random seed | Reproducibility setting |
| Timestamp | Training time |
| Artifact path | Project-relative Joblib model location |

Experiment details are stored in the JSON tracker and synchronized to SQLite. The
JSON field names and list format are retained for existing history files.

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

## 9. Current limits

The UI supports one selected algorithm or training all available algorithms.
Classification requires two or more examples per class in both train and test splits;
regression requires a numeric target and enough rows for the selected split.
Cross-validation and grid tuning are optional and run against training data. Deep
learning frameworks and GPU workflows are not currently included.

---

**Document status:** Implemented Scikit-learn workflow
**Last updated:** 2026-12-29
