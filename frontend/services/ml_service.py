import pandas as pd

from ml_engine.analysis.dataset_analysis import (
    analyze_dataset,
    get_column_profile,
)

from ml_engine.analysis.data_validation import (
    get_validation_report,
)

from ml_engine.dataset.dataset import (
    validate_dataset,
    remove_duplicates,
)

from ml_engine.training.classification_pipeline import (
    train_classification_pipeline,
)

from ml_engine.training.regression_pipeline import (
    train_regression_pipeline,
)

from ml_engine.training.auto_trainer import auto_train

from ml_engine.training.predictor import (
    predict,
    predict_proba,
)

from ml_engine.training.experiment_tracker import (
    get_experiments,
    get_experiment,
    delete_experiment,
    clear_experiments,
)


def load_uploaded_dataset(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Please upload a dataset.")

    df = pd.read_csv(uploaded_file)
    validate_dataset(df)

    return df


def analyze_uploaded_dataset(df):
    return analyze_dataset(df)


def validate_uploaded_dataset(df, target_column=None):
    return get_validation_report(df, target_column)


def get_dataset_profile(df, column):
    return get_column_profile(df, column)


def prepare_training_data(df, target_column):
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    df = remove_duplicates(df.copy())

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def train_selected_model(
    df,
    target_column,
    task_type,
    model_name,
    test_size=0.2,
    random_state=42,
    model_params=None,
):
    from pathlib import Path

    upload_dir = Path("artifacts/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = upload_dir / "current_dataset.csv"
    df.to_csv(dataset_path, index=False)

    if task_type == "classification":
        return train_classification_pipeline(
            file_path=str(dataset_path),
            target_column=target_column,
            model_name=model_name,
            test_size=test_size,
            random_state=random_state,
            model_params=model_params,
        )

    if task_type == "regression":
        return train_regression_pipeline(
            file_path=str(dataset_path),
            target_column=target_column,
            model_name=model_name,
            test_size=test_size,
            random_state=random_state,
            model_params=model_params,
        )

    raise ValueError("Unsupported task type.")


def train_all_models(
    df,
    target_column,
    task_type="classification",
    test_size=0.2,
    random_state=42,
):
    X, y = prepare_training_data(df, target_column)

    return auto_train(
        X=X,
        y=y,
        task_type=task_type,
        test_size=test_size,
        random_state=random_state,
    )


def make_prediction(model_path, input_data):
    return predict(model_path, input_data)


def make_probability_prediction(model_path, input_data):
    return predict_proba(model_path, input_data)


def fetch_experiments():
    return get_experiments()


def fetch_experiment(experiment_id):
    return get_experiment(experiment_id)


def remove_experiment(experiment_id):
    return delete_experiment(experiment_id)


def remove_all_experiments():
    return clear_experiments()