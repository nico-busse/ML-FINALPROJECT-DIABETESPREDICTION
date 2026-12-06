from sklearn.metrics import classification_report, roc_auc_score
from sklearn.svm import SVC, LinearSVC

from dataprocess import load_and_split

# Update these after tuning
BEST_PARAMS = {"C": 1.0, "gamma": "scale"}

RUN_FINAL_TEST = False 


def build_best_svm():
    return LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=5000)


def evaluate(model, X, y, name):
    preds = model.predict(X)
    auc = roc_auc_score(y, model.decision_function(X))
    print(f"\n{name}  (ROC-AUC = {auc:.4f})")
    print(classification_report(y, preds, digits=4))
    return auc


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

    linear = LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=5000)
    linear.fit(X_train, y_train)
    evaluate(linear, X_val, y_val, "Linear SVM - validation")

    
    best_auc, best_params = -1, None
    for C in [0.1, 1, 10]:
        for gamma in ["scale", 0.01, 0.1]:
            model = SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced")
            model.fit(X_train, y_train)
            auc = evaluate(model, X_val, y_val, f"RBF C={C} gamma={gamma} - validation")
            if auc > best_auc:
                best_auc, best_params = auc, {"C": C, "gamma": gamma}

    print(f"\nBest validation ROC-AUC {best_auc:.4f} with {best_params}")
    print("Copy these into BEST_PARAMS at the top of this file.")

    if RUN_FINAL_TEST:
        final = build_best_svm().fit(X_train, y_train)
        evaluate(final, X_test, y_test, "FINAL - test")