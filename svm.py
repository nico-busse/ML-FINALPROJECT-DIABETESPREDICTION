from sklearn.metrics import classification_report, average_precision_score
from sklearn.svm import SVC, LinearSVC

def prc(model, X, y, name):
    prc = average_precision_score(y, model.decision_function(X))
    return prc


def build_best_svm(X_train, y_train, X_val, y_val, cw=None):
    best_pr_auc, best_C = -1, None
    for C in [0.001, 0.01, 0.1, 1, 10]:
        model = LinearSVC(C=C, class_weight=cw, dual=False, max_iter=5000)
        model.fit(X_train, y_train)
        pr_auc = prc(model, X_val, y_val, f"Linear SVM C={C} - validation")
        if pr_auc > best_pr_auc:
            best_pr_auc, best_C = pr_auc, C

    return LinearSVC(C=best_C, class_weight=cw, dual=False, max_iter=5000)
