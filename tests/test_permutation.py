
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.analysis.permutation import calculate_permutation_importance


df = pd.read_csv("datasets/model_lab_demo_dataset.csv")

X = df.drop(columns=["Purchased"])
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("preprocessor", build_preprocessor(
        ["Age", "Salary"],
        ["Gender", "City"]
    )),
    ("classifier", RandomForestClassifier(random_state=42))
])

model.fit(X_train, y_train)

result = calculate_permutation_importance(
    model,
    X_test,
    y_test
)

print(result)

assert not result.empty
assert "importance_mean" in result.columns
assert "importance_std" in result.columns

print("\nPermutation importance test passed!")
