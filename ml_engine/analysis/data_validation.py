
import pandas as pd
import numpy as np


def validate_data_quality(df):
    """
    Analyze dataset quality and identify potential issues.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")

    if df.empty:
        raise ValueError("Dataset is empty")

    issues = []
    warnings = []

    # Duplicate columns
    if df.columns.duplicated().any():
        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        issues.append({
            "type": "duplicate_columns",
            "columns": duplicates
        })

    # Missing values
    missing = df.isnull().sum()

    for column, count in missing.items():
        if count > 0:
            warnings.append({
                "type": "missing_values",
                "column": column,
                "count": int(count),
                "percentage": round(
                    count / len(df) * 100, 2
                )
            })

    # Duplicate rows
    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:
        warnings.append({
            "type": "duplicate_rows",
            "count": duplicate_count
        })

    # Infinite values
    numerical_df = df.select_dtypes(include="number")

    for column in numerical_df.columns:
        infinite_count = int(
            np.isinf(numerical_df[column]).sum()
        )

        if infinite_count > 0:
            issues.append({
                "type": "infinite_values",
                "column": column,
                "count": infinite_count
            })

    # Constant columns
    for column in df.columns:
        if df[column].nunique(dropna=False) <= 1:
            warnings.append({
                "type": "constant_column",
                "column": column
            })

    return {
        "is_valid": len(issues) == 0,
        "total_issues": len(issues),
        "total_warnings": len(warnings),
        "issues": issues,
        "warnings": warnings
    }


def detect_data_leakage(df, target_column):
    """
    Identify potential target leakage indicators.

    This is a heuristic check, not a definitive leakage detector.
    """

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found"
        )

    warnings = []

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Exact target copies
    for column in X.columns:
        if X[column].equals(y):
            warnings.append({
                "feature": column,
                "reason": "Exact copy of target"
            })

    # Perfect numerical correlation
    if pd.api.types.is_numeric_dtype(y):
        for column in X.select_dtypes(include="number").columns:
            correlation = X[column].corr(y)

            if pd.notna(correlation) and abs(correlation) >= 0.9999:
                warnings.append({
                    "feature": column,
                    "reason": "Near-perfect target correlation",
                    "correlation": float(correlation)
                })

    return {
        "target_column": target_column,
        "potential_leakage_count": len(warnings),
        "warnings": warnings
    }


def get_validation_report(df, target_column=None):
    """
    Generate a complete validation report.
    """

    quality_report = validate_data_quality(df)

    leakage_report = None

    if target_column is not None:
        leakage_report = detect_data_leakage(
            df,
            target_column
        )

    return {
        "data_quality": quality_report,
        "data_leakage": leakage_report
    }
