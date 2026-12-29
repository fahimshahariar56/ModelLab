# ModelLab — Model Evaluation

## 1. Purpose

Model evaluation measures how well a trained model performs on data that was not used to fit it. The correct metric depends on the problem, data distribution and practical objective.

## 2. Regression Metrics

| Metric | Meaning | General interpretation |
|---|---|---|
| MAE | Mean Absolute Error | Average absolute prediction error |
| MSE | Mean Squared Error | Average squared prediction error |
| RMSE | Root Mean Squared Error | Error in the target's original unit |
| R² | Coefficient of determination | Relative goodness of fit against a mean baseline |

Formulas:

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

\[
RMSE = \sqrt{MSE}
\]

\[
R^2 = 1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}
\]

Lower MAE, MSE and RMSE are generally better. R² is often higher-is-better, but it must be interpreted in context and can be negative.

## 3. Classification Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Fraction of predictions that are correct |
| Precision | Fraction of positive predictions that are correct |
| Recall | Fraction of actual positives detected |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Counts of correct and incorrect class predictions |

\[
Precision = \frac{TP}{TP+FP}
\]

\[
Recall = \frac{TP}{TP+FN}
\]

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

Accuracy alone can be misleading for imbalanced datasets. Precision, recall, F1, PR-AUC and class-specific results may be more informative.

## 4. Evaluation Practices

- Keep a test set separate from training and model selection.
- Use cross-validation when appropriate.
- Compare models on consistent splits.
- Check for class imbalance.
- Inspect confusion matrices for classification.
- Review residuals for regression.
- Consider overfitting and underfitting.
- Report limitations and data constraints.

## 5. Model Comparison

Model comparison groups runs by task and registered dataset and shows the recorded
scalar metrics. Runs without a common metric cannot be charted together. Always
interpret these values alongside split and dataset details. The application includes:
- Dataset and split information.
- Model and hyperparameter configuration.
- Evaluation metrics.
- Training duration where measured.
- Notes about preprocessing.
- Clear identification of the evaluation dataset.

Do not compare scores from different splits as if they were directly equivalent.

## 6. Visual Reports

Potential visualizations:
- Confusion matrix.
- ROC curve.
- Precision-recall curve.
- Residual plot.
- Actual versus predicted plot.
- Feature importance, where supported and interpreted carefully.
- Learning curves.

## 7. Results Integrity

Never invent performance numbers. Only publish metrics produced by an executed and reproducible experiment. Include the dataset, split strategy and metric definitions alongside reported scores.

## 8. Current implementation

Training records accuracy, precision, recall, F1-score, and a confusion matrix for
classification, and MAE, MSE, RMSE, and R² for regression. Optional cross-validation
records mean and standard deviation. The UI displays recorded metrics, classification
reports, confusion matrices, and regression held-out actual-versus-predicted values.
ROC-AUC, threshold curves, and duration are not currently recorded.

---

**Document status:** Implemented evaluation workflows
**Last updated:** 2026-12-29
