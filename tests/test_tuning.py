
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.training.tuning import tune_model


df = pd.read_csv("datasets/model_lab_demo_dataset.csv")

X = df.drop(columns=["Purchased"])
y = df["Purchased"]

preprocessor = build_preprocessor(
    ["Age", "Salary"],
    ["Gender", "City"]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

results = tune_model(
    model,
    X,
    y,
    param_grid,
    cv=5
)

print("Best Parameters:", results["best_params"])
print("Best Score:", results["best_score"])

assert results["best_model"] is not None
assert "classifier__C" in results["best_params"]

print("Hyperparameter tuning test passed!")
