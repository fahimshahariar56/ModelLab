
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_feature_importance(importance_df, top_n=10):
    """
    Visualize model feature importance.
    """
    data = importance_df.head(top_n).sort_values(
        by="importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=data,
        x="importance",
        y="feature",
        ax=ax
    )

    ax.set_title("Feature Importance", fontsize=16)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Features")

    plt.tight_layout()
    return fig


def plot_permutation_importance(importance_df, top_n=10):
    """
    Visualize permutation feature importance.
    """
    data = importance_df.head(top_n).sort_values(
        by="importance_mean",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        data["feature"],
        data["importance_mean"],
        xerr=data["importance_std"],
        capsize=4
    )

    ax.set_title("Permutation Importance", fontsize=16)
    ax.set_xlabel("Mean Importance")
    ax.set_ylabel("Features")

    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df):
    """
    Visualize numerical feature correlations.
    """
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        raise ValueError("No numerical columns available")

    correlation = numerical_df.corr()

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Correlation Heatmap", fontsize=16)

    plt.tight_layout()
    return fig


def plot_target_distribution(df, target_column):
    """
    Visualize target variable distribution.
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found"
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    if (
        pd.api.types.is_numeric_dtype(df[target_column])
        and df[target_column].nunique() > 15
    ):
        sns.histplot(
            df[target_column].dropna(),
            kde=True,
            ax=ax
        )
        ax.set_ylabel("Frequency")
    else:
        sns.countplot(
            data=df,
            x=target_column,
            ax=ax
        )
        ax.set_ylabel("Count")

    ax.set_title("Target Distribution", fontsize=16)
    ax.set_xlabel(target_column)

    plt.xticks(rotation=30)
    plt.tight_layout()

    return fig
