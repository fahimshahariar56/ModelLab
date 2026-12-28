import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml_engine.preprocessing.transformer import build_preprocessor
from ml_engine.evaluation.comparison import compare_models


# 1. Load dataset
df = pd.read_csv("datasets/model_lab_demo_dataset.csv")

# 2. Separate features and target
X = df.drop(columns=["Purchased"])
y = df["Purchased"]

# 3. Identify columns
numerical_columns = ["Age", "Salary"]
categorical_columns = ["Gender", "City"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Build preprocessor
preprocessor = build_preprocessor(
    numerical_columns,
    categorical_columns
)

# 6. Transform training and testing data
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

# 7. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42)
}

# 8. Compare models
results = compare_models(
    models,
    X_train,
    X_test,
    y_train,
    y_test
)

# 9. Display results
for model_name, metrics in results.items():
    print(f"\n{model_name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")