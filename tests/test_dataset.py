from ml_engine.dataset.dataset import load_dataset, validate_dataset, detect_missing_values

df = load_dataset("data/sample_dataset.csv")

print(df.head())
print(df.describe())

result = validate_dataset(df)

print("Dataset Valid:", result)


# missing values detection

df = load_dataset("sample.csv")

missing = detect_missing_values(df)

print("Missing Values:")
print(missing)