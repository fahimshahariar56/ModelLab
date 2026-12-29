
import pandas as pd
import numpy as np


def analyze_dataset(df):
    """
    Generate a complete dataset analysis report.
    """

    if df.empty:
        raise ValueError("Dataset is empty")

    numerical_df = df.select_dtypes(include="number")
    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    analysis = {
        "overview": {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "total_cells": int(df.size),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum() / (1024 ** 2), 4
            ),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "missing_values": {},
        "column_types": {},
        "numerical_summary": {},
        "categorical_summary": {},
        "correlation": {}
    }

    # Missing values
    missing = df.isnull().sum()

    analysis["missing_values"] = {
        column: {
            "count": int(missing[column]),
            "percentage": round(
                missing[column] / len(df) * 100, 2
            )
        }
        for column in df.columns
    }

    # Column information
    for column in df.columns:
        analysis["column_types"][column] = {
            "dtype": str(df[column].dtype),
            "unique_values": int(df[column].nunique()),
            "null_count": int(df[column].isnull().sum())
        }

    # Numerical statistics
    if not numerical_df.empty:
        numerical_summary = numerical_df.describe().T

        analysis["numerical_summary"] = (
            numerical_summary.replace(
                [np.inf, -np.inf], np.nan
            ).round(3).to_dict(orient="index")
        )

    # Categorical statistics
    for column in categorical_df.columns:
        analysis["categorical_summary"][column] = {
            "unique_values": int(categorical_df[column].nunique()),
            "most_frequent": (
                str(categorical_df[column].mode().iloc[0])
                if not categorical_df[column].mode().empty
                else None
            ),
            "most_frequent_count": int(
                categorical_df[column].value_counts().iloc[0]
            ) if not categorical_df[column].value_counts().empty else 0
        }

    # Correlation
    if numerical_df.shape[1] >= 2:
        analysis["correlation"] = (
            numerical_df.corr()
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .round(3)
            .to_dict()
        )

    return analysis


def get_column_profile(df, column):
    """
    Generate detailed profile for a single column.
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found")

    series = df[column]

    profile = {
        "column": column,
        "dtype": str(series.dtype),
        "total_count": int(len(series)),
        "missing_count": int(series.isnull().sum()),
        "missing_percentage": round(
            series.isnull().mean() * 100, 2
        ),
        "unique_count": int(series.nunique())
    }

    if pd.api.types.is_numeric_dtype(series):
        profile["statistics"] = {
            "mean": float(series.mean()) if series.notna().any() else None,
            "median": float(series.median()) if series.notna().any() else None,
            "std": float(series.std()) if series.notna().any() else None,
            "min": float(series.min()) if series.notna().any() else None,
            "max": float(series.max()) if series.notna().any() else None
        }
    else:
        profile["top_values"] = (
            series.value_counts()
            .head(10)
            .to_dict()
        )

    return profile
