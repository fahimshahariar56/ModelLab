
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor
)

from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB


CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression,
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "Gradient Boosting": GradientBoostingClassifier,
    "Extra Trees": ExtraTreesClassifier,
    "Support Vector Machine": SVC,
    "K-Nearest Neighbors": KNeighborsClassifier,
    "Naive Bayes": GaussianNB
}


REGRESSION_MODELS = {
    "Linear Regression": LinearRegression,
    "Ridge Regression": Ridge,
    "Lasso Regression": Lasso,
    "Decision Tree": DecisionTreeRegressor,
    "Random Forest": RandomForestRegressor,
    "Gradient Boosting": GradientBoostingRegressor,
    "Extra Trees": ExtraTreesRegressor,
    "Support Vector Regression": SVR,
    "K-Nearest Neighbors": KNeighborsRegressor
}


def get_available_models(task_type):
    if task_type == "classification":
        return list(CLASSIFICATION_MODELS.keys())

    elif task_type == "regression":
        return list(REGRESSION_MODELS.keys())

    else:
        raise ValueError(
            "Task type must be 'classification' or 'regression'"
        )


def create_model(model_name, task_type, **parameters):
    if task_type == "classification":
        models = CLASSIFICATION_MODELS

    elif task_type == "regression":
        models = REGRESSION_MODELS

    else:
        raise ValueError("Unsupported task type")

    if model_name not in models:
        raise ValueError(
            f"Model '{model_name}' is not available for {task_type}"
        )

    return models[model_name](**parameters)


def get_model_parameters(model_name, task_type):
    model = create_model(model_name, task_type)

    return model.get_params()
