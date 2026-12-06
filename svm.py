from sklearn.metrics import classification_report, average_precision_score
from sklearn.svm import SVC, LinearSVC

from dataprocess import load_and_split

# Update these after tuning


RUN_FINAL_TEST =  False # set to true to run the final test after tuning


BEST_PARAMS = {"C": 1.0}

def build_best_svm():
    return LinearSVC(class_weight="balanced", dual=False, max_iter=5000, **BEST_PARAMS)


def evaluate(model, X, y, name):
    preds = model.predict(X)
    prc = average_precision_score(y, model.decision_function(X))
    print(f"\n{name}  (PR-AUC = {prc:.4f}, baseline = {y.mean():.4f})")
    print(classification_report(y, preds, digits=4))
    return prc


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

    best_pr_auc, best_C = -1, None
    for C in [0.001, 0.01, 0.1, 1, 10]:
        model = LinearSVC(C=C, class_weight="balanced", dual=False, max_iter=5000)
        model.fit(X_train, y_train)
        pr_auc = evaluate(model, X_val, y_val, f"Linear SVM C={C} - validation")
        if pr_auc > best_pr_auc:
            best_pr_auc, best_C = pr_auc, C

    print(f"\nBest linear C: {best_C} (validation PR-AUC {best_pr_auc:.4f})")
    print("Copy this into BEST_PARAMS at the top of this file.")

    if RUN_FINAL_TEST:
        final = build_best_svm().fit(X_train, y_train)
        evaluate(final, X_test, y_test, "FINAL - test")