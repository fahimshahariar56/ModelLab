from ml_engine.dataset.pipeline import prepare_dataset

result = prepare_dataset(
    "sample.csv",
    "Purchased"
)

print("Total Samples:", result["total_samples"])
print("Total Features:", result["total_features"])

print("X Train:", result["X_train"].shape)
print("X Test:", result["X_test"].shape)

print("Y Train:", result["y_train"].shape)
print("Y Test:", result["y_test"].shape)