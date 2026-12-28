
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.training.persistence import save_model, load_model


# 1. Load dataset
df = pd.read_csv("datasets/model_lab_demo_dataset.csv")

X = df.drop(columns=["Purchased"])
y = df["Purchased"]

# 2. Identify columns
numerical_columns = ["Age", "Salary"]
categorical_columns = ["Gender", "City"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Build complete ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", build_preprocessor(
            numerical_columns,
            categorical_columns
        )),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Get predictions before saving
original_predictions = model.predict(X_test)

# 7. Save model
model_path = "artifacts/models/logistic_regression.joblib"
save_model(model, model_path)

print("Model saved successfully!")

# 8. Load model
loaded_model = load_model(model_path)

print("Model loaded successfully!")

# 9. Predict using loaded model
loaded_predictions = loaded_model.predict(X_test)

# 10. Verify predictions
assert np.array_equal(
    original_predictions,
    loaded_predictions
), "Predictions do not match!"

print("Persistence test passed!")
print("Original predictions:", original_predictions)
print("Loaded predictions:", loaded_predictions)
