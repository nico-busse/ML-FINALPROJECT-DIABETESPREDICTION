"""Feature analysis for the final SVM.

Run from finalproject/:
    python feature_analysis.py

Needs svm.py's build_best_svm() to return your final model (LinearSVC),
and: pip install matplotlib
"""
import os

from randfor import build_best_rf
from logreg import build_best_lr
from adaboost import build_best_adaboost

# Create output directory
OUTPUT_DIR = "featureplots"
os.makedirs(OUTPUT_DIR, exist_ok=True)
import matplotlib
matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from dataprocess import load_and_split
from svm import build_best_svm

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
cols = X_train.columns


# Correlation with the label (linear, one feature at a time)
corr = X_train.corrwith(y_train).sort_values(key=abs, ascending=False)
print("\nCorrelation with Diabetes_binary:\n", corr.round(3))

# 2) Mutual information (also catches non-linear relationships)
mi = pd.Series(mutual_info_classif(X_train, y_train, random_state=42), index=cols)
mi = mi.sort_values(ascending=False)
print("\nMutual information:\n", mi.round(4))

# ---- SVM ----
svm = build_best_svm(X_train, y_train, X_val, y_val).fit(X_train, y_train)
print(f"\nSVM validation: {average_precision_score(y_val, svm.decision_function(X_val)):.4f}")

# 3) Coefficients (linear model only: signed, comparable weights since features are scaled)
if hasattr(svm, "coef_"):
    coefs = pd.Series(svm.coef_[0], index=cols).sort_values(key=abs, ascending=False)
    print("\nSVM coefficients (+ pushes toward diabetic):\n", coefs.round(3))
    coefs.sort_values().plot.barh(figsize=(8, 8))
    plt.title("Linear SVM coefficients")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "svm_coefficients.png"), dpi=150)
    plt.close()

# 4) Permutation importance on validation data (works with any model)
perm = permutation_importance(svm, X_val, y_val, scoring="average_precision",
                              n_repeats=10, random_state=42, n_jobs=-1)
svm_perm = pd.Series(perm.importances_mean, index=cols).sort_values(ascending=False)
print("\nPermutation importance, SVM (validation PR-AUC drop):\n", svm_perm.round(4))

svm_perm.sort_values().plot.barh(figsize=(8, 8))
plt.xlabel("Drop in PR-AUC when feature is shuffled")
plt.title("SVM permutation importance (validation set)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "svm_permutation_importance.png"), dpi=150)
plt.close()

# 5) Ablation: do the engineered features help?
eng = ["PoorPhysHealth", "PoorMentHealth"]
Xtr_ne, Xv_ne = X_train.drop(columns=eng), X_val.drop(columns=eng)
svm_no_eng = build_best_svm(Xtr_ne, y_train, Xv_ne, y_val).fit(Xtr_ne, y_train)
prc_with = average_precision_score(y_val, svm.decision_function(X_val))
prc_without = average_precision_score(y_val, svm_no_eng.decision_function(Xv_ne))
print(f"\nAblation - validation PR-AUC with engineered features: {prc_with:.4f}, without: {prc_without:.4f}")
# ---- Other models (add when implemented) ----
# Same pattern as the SVM section: build the model, fit on X_train, then run
# permutation_importance on X_val so the rankings can be compared across models.
discrete = [c not in ["BMI", "MentHlth", "PhysHlth"] for c in cols]
mi = pd.Series(mutual_info_classif(X_train, y_train, discrete_features=discrete,
                                   random_state=42), index=cols)
# ---- (model name) ----
# model = ...

# ---- Random Forest ----
