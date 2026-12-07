<<<<<<< HEAD
from sklearn.metrics import average_precision_score
from sklearn.ensemble import RandomForestClassifier
=======
from sklearn.metrics import classification_report, average_precision_score
from sklearn.ensemble import RandomForestClassifier

>>>>>>> 7afedfd (bug fixes and minor changes in randfor and main, adaboost, compare_models, and beginning of feature_analysis.py)
def prc(model, X, y, name):
    prc = average_precision_score(y, model.predict_proba(X)[:, 1])
    return prc


def make_rf(n_estimators, max_depth, cw=None):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight=cw, n_jobs=-1, random_state=42,)

def build_best_randforest(X_train, y_train, X_val, y_val, cw=None):
    best_pr_auc, best_params = -1, None
    for n in [100, 200]:
        for depth in [5, 10, 20]:
            model = make_rf(n, depth, cw)
            model.fit(X_train, y_train)
            pr_auc = prc(model, X_val, y_val, f"RF n={n}, depth={depth} - validation")
            if pr_auc > best_pr_auc:
                best_pr_auc, best_params = pr_auc, (n, depth)
    return make_rf(best_params[0], best_params[1], cw)
