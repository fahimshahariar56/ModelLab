def train_model(model, X_train, y_train):
    """
    Train the given model using the provided training data.

    Args:
        model: The machine learning model to be trained.
        X_train: Features for training.
        y_train: Target variable for training.

    Returns:
        The trained model.
    """
    model.fit(X_train, y_train)
    return model