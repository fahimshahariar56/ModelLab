import pandas as pd

# One-hot encoding function

def one_hot_encode(df, columns):

    df = df.copy()

    df = pd.get_dummies(
        df,
        columns=columns,
        dtype=int
    )

    return df