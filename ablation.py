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
svm = build_best_svm(X_train, y_train, X_val, y_val).fit(X_train, y_train)

# 5) Ablation: do the engineered features help?
eng = ["PoorPhysHealth", "PoorMentHealth", "InactiveObese", "LowIncomeNoHealthcare", "CardioRiskCount"]
Xtr_ne, Xv_ne = X_train.drop(columns=eng), X_val.drop(columns=eng)
svm_no_eng = build_best_svm(Xtr_ne, y_train, Xv_ne, y_val).fit(Xtr_ne, y_train)
prc_with = average_precision_score(y_val, svm.decision_function(X_val))
prc_without = average_precision_score(y_val, svm_no_eng.decision_function(Xv_ne))
print(f"\nAblation - validation PR-AUC with engineered features: {prc_with:.4f}, without: {prc_without:.4f}")

discrete = [c not in ["BMI", "MentHlth", "PhysHlth"] for c in cols]
mi = pd.Series(mutual_info_classif(X_train, y_train, discrete_features=discrete,
                                   random_state=42), index=cols)
