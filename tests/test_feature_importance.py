
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.analysis.feature_importance import get_feature_importance


df = pd.read_csv("datasets/model_lab_demo_dataset.csv")

X = df.drop(columns=["Purchased"])
y = df["Purchased"]

model = Pipeline([
    ("preprocessor", build_preprocessor(
        ["Age", "Salary"],
        ["Gender", "City"]
    )),
    ("classifier", RandomForestClassifier(random_state=42))
])

model.fit(X, y)

feature_importance = get_feature_importance(
    model,
    X.columns
)

print(feature_importance)

assert not feature_importance.empty
assert "feature" in feature_importance.columns
assert "importance" in feature_importance.columns

print("\nFeature importance test passed!")
