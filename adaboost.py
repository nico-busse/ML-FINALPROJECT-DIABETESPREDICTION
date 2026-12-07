from sklearn.metrics import average_precision_score
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

def prc(model, X, y):
    return average_precision_score(y, model.predict_proba(X)[:, 1])


def make_adaboost_model(n_estimators, lr, depth, cw):
    stump = DecisionTreeClassifier(
        max_depth=depth,
        class_weight=cw,
        random_state=42
    )

    return AdaBoostClassifier(
        estimator=stump,
        n_estimators=n_estimators,
        learning_rate=lr,
        random_state=42
    )


def build_best_adaboost(X_train, y_train, X_val, y_val, cw=None):
    best_pr_auc, best_params = -1, None

    for n_estimators in [50, 100, 200]:
        for lr in [0.01, 0.1, 1.0]:
            for depth in [1, 2, 3]:

                model = make_adaboost_model(
                    n_estimators, lr, depth, cw
                )

                model.fit(X_train, y_train)
                pr_auc = prc(model, X_val, y_val)

                if pr_auc > best_pr_auc:
                    best_pr_auc = pr_auc
                    best_params = (n_estimators, lr, depth)

    n_estimators, lr, depth = best_params

    return make_adaboost_model(n_estimators, lr, depth, cw)
