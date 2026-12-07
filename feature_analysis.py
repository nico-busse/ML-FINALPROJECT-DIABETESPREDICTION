"""Feature analysis for the final SVM.

Run from finalproject/:
    python feature_analysis.py

Needs svm.py's build_best_svm() to return your final model (LinearSVC),
and: pip install matplotlib
"""
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

# Passing in all four trained models to analyze the features
def feature_analysis(X_train, y_train, X_val, y_val,
                     rf_model, lr_model, adab_model, svm_model):

    # The script will be appended as a DataFrame as it goes; converted to CSV afterwards
    features = X_train.columns

    # creates the folder for the results to be saved in
    os.makedirs("featureplots", exist_ok=True)

    # 1) Correlation with the label (linear, one feature at a time)
    corr = X_train.corrwith(y_train).sort_values(key=abs, ascending=False)

    df1 = pd.DataFrame({"Correlation": corr})

    # 2) Mutual information (also catches non-linear relationships)
    mi = pd.Series(mutual_info_classif(X_train, y_train, random_state=42), index=features)
    mi = mi.sort_values(ascending=False)

    df2 = pd.DataFrame({"Mutual Info": mi})

    # 3) Perm SVM
    perm = permutation_importance(svm_model, X_val, y_val, scoring="average_precision",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    svm_perm = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)

    df3 = pd.DataFrame({"Perm. importance: SVM": svm_perm})

    # 4) Perm LR 
    perm = permutation_importance(lr_model, X_val, y_val, scoring="average_precision",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    lr_perm = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)

    df4 = pd.DataFrame({"Perm. importance: LR": lr_perm})

    # 5) Perm AdaBoost
    perm = permutation_importance(adab_model, X_val, y_val, scoring="average_precision",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    adab_perm = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)

    df5 = pd.DataFrame({"Perm. importance: AdaBoost": adab_perm})

    # 6) Perm RandFor
    perm = permutation_importance(rf_model, X_val, y_val, scoring="average_precision",
                                  n_repeats=10, random_state=42, n_jobs=-1)
    rf_perm = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)
    
    df6 = pd.DataFrame({"Perm. importance: RandForest": rf_perm})

    # Combining the columns together to make one csv
    feature_analysis = pd.concat([df1, df2, df3, df4, df5, df6], axis=1)

    feature_analysis.round(4).to_csv("feature_importance.csv", index_label="Feature")

    "Plotting these methods of feature analysis"

    # Correlation
    correlation_chart = feature_analysis["Correlation"].nlargest(5)
    correlation_chart.sort_values().plot.barh(title="Correlation: Top 5")
    plt.tight_layout()
    plt.savefig("featureplots/top5_Correlation.png", dpi=150)
    plt.close()     

    # Mutual Info 
    mi_chart = feature_analysis["Mutual Info"].nlargest(5)
    mi_chart.sort_values().plot.barh(title="Mutual Info: Top 5")
    plt.tight_layout()
    plt.savefig("featureplots/top5_MI.png", dpi=150)
    plt.close() 

    # Perm. importance: SVM
    svm_chart = feature_analysis["Perm. importance: SVM"].nlargest(5)
    svm_chart.sort_values().plot.barh(title="Perm. Importance (SVM): Top 5")
    plt.tight_layout()
    plt.savefig("featureplots/top5_SVM.png", dpi=150)
    plt.close()

    # Perm. importance: LR
    lr_chart = feature_analysis["Perm. importance: LR"].nlargest(5)
    lr_chart.sort_values().plot.barh(title="Perm. Importance (LR): Top 5")
    plt.tight_layout()
    plt.savefig("featureplots/top5_LR.png", dpi=150)
    plt.close()

    # Perm. importance: AdaBoost
    adab_chart = feature_analysis["Perm. importance: AdaBoost"].nlargest(5)
    adab_chart.sort_values().plot.barh(title="Perm. Importance (AdaBoost): Top 5")
    plt.tight_layout()
    plt.savefig("featureplots/top5_AdaBoost.png", dpi=150)
    plt.close()

    # Perm. importance: RandForest
    rf_chart = feature_analysis["Perm. importance: RandForest"].nlargest(5)
    rf_chart.sort_values().plot.barh(title="Perm. Importance (RandForest): Top 5")
    plt.tight_layout()
    plt.savefig("featureplots/top5_RandForest.png", dpi=150)
    plt.close()

    "Now, analyzing the linear weights in the RandomForest and Logistic Regression Models"

   
    _lr_weights = lr_model.coef_[0]
    # Features and weights are already in corresponding positions, so this is way to use
    lr_weights = pd.Series(_lr_weights, index=features)

    _svm_weights = svm_model.coef_[0]
    svm_weights = pd.Series(_svm_weights, index=features)

    # Representing the linear weights visually:
    lr_weights.sort_values().plot.barh(figsize=(8, 8), title="Logistic Regression weights")
    plt.tight_layout()
    plt.savefig("featureplots/lr_weights.png", dpi=150)
    plt.close()

    svm_weights.sort_values().plot.barh(figsize=(8, 8), title="SVM weights")
    plt.tight_layout()
    plt.savefig("featureplots/svm_weights.png", dpi=150)
    plt.close()


