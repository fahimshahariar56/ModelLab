
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)


def plot_confusion_matrix(y_true, y_pred):
    """Visualize classification confusion matrix."""

    matrix = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    plt.tight_layout()
    return fig


def plot_roc_curve(y_true, y_scores):
    """Visualize binary classification ROC curve."""

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"ROC AUC = {roc_auc:.3f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()

    plt.tight_layout()
    return fig


def plot_precision_recall_curve(y_true, y_scores):
    """Visualize precision-recall curve."""

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_scores
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(recall, precision)

    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(y_true, y_pred):
    """Visualize actual versus predicted regression values."""

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(
        y_true,
        y_pred,
        alpha=0.7
    )

    minimum = min(np.min(y_true), np.min(y_pred))
    maximum = max(np.max(y_true), np.max(y_pred))

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect Prediction"
    )

    ax.set_title("Actual vs Predicted")
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")
    ax.legend()

    plt.tight_layout()
    return fig


def plot_residuals(y_true, y_pred):
    """Visualize regression residual distribution."""

    residuals = np.asarray(y_true) - np.asarray(y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.scatterplot(
        x=y_pred,
        y=residuals,
        ax=ax
    )

    ax.axhline(0, linestyle="--")

    ax.set_title("Residual Plot")
    ax.set_xlabel("Predicted Values")
    ax.set_ylabel("Residuals")

    plt.tight_layout()
    return fig


def plot_residual_distribution(y_true, y_pred):
    """Visualize residual distribution."""

    residuals = np.asarray(y_true) - np.asarray(y_pred)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.histplot(
        residuals,
        kde=True,
        ax=ax
    )

    ax.set_title("Residual Distribution")
    ax.set_xlabel("Residuals")
    ax.set_ylabel("Frequency")

    plt.tight_layout()
    return fig
