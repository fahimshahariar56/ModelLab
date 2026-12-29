
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.evaluation.cross_validation import perform_cross_validation


# Load dataset
df = pd.read_csv("datasets/model_lab_demo_dataset.csv")

X = df.drop(columns=["Purchased"])
y = df["Purchased"]

numerical_columns = ["Age", "Salary"]
categorical_columns = ["Gender", "City"]

# Build complete pipeline
model = Pipeline([
    ("preprocessor", build_preprocessor(
        numerical_columns,
        categorical_columns
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Perform cross-validation
results = perform_cross_validation(
    model,
    X,
    y,
    cv=5
)

# Display results
for metric, values in results.items():
    print(f"\n{metric}")
    print("Mean:", values["mean"])
    print("Standard Deviation:", values["std"])

print("\nCross-validation test passed!")
