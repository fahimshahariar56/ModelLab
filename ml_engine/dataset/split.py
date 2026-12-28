from sklearn.model_selection import train_test_split


def split_dataset(x, y, train_size=0.2, random_state=42):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=train_size, random_state=random_state
    )
    return x_train, x_test, y_train, y_test