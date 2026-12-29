import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)



# Evaluate classification metrics

def evaluate_classification(y_true, y_pred):
    class_labels = np.unique(
        np.concatenate(
            [
                np.asarray(y_true),
                np.asarray(y_pred),
            ]
        )
    )
    average = "binary" if len(class_labels) == 2 else "weighted"
    metric_options = {
        "average": average,
        "zero_division": 0,
    }
    if average == "binary":
        metric_options["pos_label"] = (
            1 if 1 in class_labels else class_labels[-1]
        )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, **metric_options),
        "recall": recall_score(y_true, y_pred, **metric_options),
        "f1_score": f1_score(y_true, y_pred, **metric_options),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_labels),
        "class_labels": class_labels,
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        ),
    }
    
    

# Evaluate regression metrics

def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)

    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2_score": r2_score(y_true, y_pred)
    }