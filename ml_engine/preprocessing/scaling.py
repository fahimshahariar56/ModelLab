import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def scale_features(df, columns, method="standard"):

    df = df.copy()

    if method == "standard":
        scaler = StandardScaler()

    elif method == "minmax":
        scaler = MinMaxScaler()

    else:
        raise ValueError("Unsupported scaling method")

    df[columns] = scaler.fit_transform(df[columns])

    return df