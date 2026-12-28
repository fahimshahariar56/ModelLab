from ml_engine.dataset.pipeline import prepare_dataset

result = prepare_dataset(
    "datasets/model_lab_demo_dataset.csv",
    "Purchased"
)

print("Dataset preparation successful!")

print("\nTotal Samples:", result["total_samples"])
print("Total Features:", result["total_features"])

print("\nX_train shape:", result["X_train"].shape)
print("X_test shape:", result["X_test"].shape)

print("\ny_train shape:", result["y_train"].shape)
print("y_test shape:", result["y_test"].shape)