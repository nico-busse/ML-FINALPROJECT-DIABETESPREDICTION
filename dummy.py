from sklearn.dummy import DummyClassifier

def build_best_dummy(X_train, y_train):
    # Building a dummy classifier that blindly chooses the most frequent class (0 in this case)
    model = DummyClassifier(strategy="most_frequent")
    return model