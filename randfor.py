from sklearn.metrics import classification_report, average_precision_score
from sklearn.linear_model import RandomForestClassifier
def prc(model, X, y, name):
    prc = average_precision_score(y, model.decision_function(X))
    return prc

def make_rf(n_estimators, max_depth, cw=None):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight=cw, n_jobs=-1, random_state=42,)

def build_best_rf(X_train, y_train, X_val, y_val, cw=None):
    best_pr_auc, best_params = -1, None
    for n in [100, 200]:
        for depth in [5, 10, 20]:
            model = make_rf(n, depth, cw)
            model.fit(X_train, y_train)
            pr_auc = prc(model, X_val, y_val, f"RF n={n}, depth={depth} - validation")
            if pr_auc > best_pr_auc:
                best_pr_auc, best_params = pr_auc, (n, depth)
    return make_rf(best_params[0], best_params[1, cw])
