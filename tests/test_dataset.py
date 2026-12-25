from ml_engine.dataset.dataset import load_dataset, validate_dataset

df = load_dataset("data/sample_dataset.csv")

print(df.head())
print(df.describe())

result = validate_dataset(df)

print("Dataset Valid:", result)