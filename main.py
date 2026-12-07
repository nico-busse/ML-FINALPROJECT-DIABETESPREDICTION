from dataprocess import load_and_split
import pandas as pd
import csv

# Modules needed for balancing
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTENC

# Machine Learning models
from svm import build_best_svm
from randfor import build_best_rf
from logreg import build_best_lr
from adaboost import build_best_adaboost
from dummy import build_best_dummy

# Modules needed for evaluation
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    precision_score,
    accuracy_score, )
from sklearn.metrics import precision_recall_curve

# Feature analysis script
from feature_analysis import feature_analysis

def Build_ML_Model(model, X_train, y_train, X_val, y_val, cw): 
    if model == "LogisticRegression":
        return build_best_lr(X_train, y_train, X_val, y_val, cw)
    elif model == "LinearSVM": 
        return build_best_svm(X_train, y_train, X_val, y_val, cw)
    elif model == "AdaBoost":
        return build_best_adaboost(X_train, y_train, X_val, y_val, cw)
    elif model == "RandomForest":
        return build_best_rf(X_train, y_train, X_val, y_val, cw)
    elif model == "Dummy":
        return build_best_dummy(X_train, y_train)
    else:
        raise ValueError(f"Unknown model: {model}")
    
# PR-AUC, Recall, Precision, F1, Accuracy --> All in a readable format
def evaluation(X_val, y_val, model_name, model, method):

    Prob_Classifiers = ["RandomForest", "LogisticRegression", "AdaBoost", "Dummy"]
    if model_name in Prob_Classifiers:
        # We only want the probs for the positive class, not the negative one
        y_pred = model.predict_proba(X_val)[:, 1]
    else: 
        y_pred = model.decision_function(X_val)

    "PR-AUC"
    precision, recall, scores = precision_recall_curve(y_val, y_pred)
    pr_auc = average_precision_score(y_val, y_pred)

    "Precision-Default, Recall-Default, f1-Default, and Accuracy"
    # Default scores, with the default threshold (either 0.5 or 0 for SVM)
    scores_default = model.predict(X_val)
    f1_default = f1_score(y_val, scores_default)
    precision_default = precision_score(y_val, scores_default)
    recall_default = recall_score(y_val, scores_default)
    accuracy = accuracy_score(y_val, scores_default)

    "Precision-Tuned, Recall-Tuned, and f1-Tuned"
    # Delcaring/initializing values
    f1_tuned = f1_default
    precision_tuned = precision_default
    recall_tuned = recall_default

    for p_score, r_score in zip(precision, recall):
        "Calculating the f1 for every point to find the best f1"
        if (p_score + r_score) > 0:
            f1 = 2 * (p_score * r_score) / (p_score + r_score) 
        else:
            f1 = 0.0
        if f1 > f1_tuned: 
            f1_tuned = f1
            precision_tuned = p_score
            recall_tuned = r_score

    return {"Model": model_name,
           "Balancing Method": method, 
           "Precision-Default": precision_default,
           "Recall-Default": recall_default,
           "F1-Default": f1_default,
           "Precision-Tuned": precision_tuned,
           "Recall-Tuned": recall_tuned,
           "F1-Tuned": f1_tuned,
           "PR-AUC": pr_auc,
           "Accuracy": accuracy}

def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

    imbalance_methods = ["UnderSampling", "OverSampling", "SMOTE_NC", "ClassWeights", "None"]
    models = ["RandomForest", "LogisticRegression", "LinearSVM", "AdaBoost"]

    # The results wll be appended as the program runs
    with open("results.csv", "w", newline="", encoding="utf-8") as results:

        # The columns within the csv:
        columns = ["Model", "Balancing Method", "Precision-Default", "Recall-Default",
           "F1-Default", "Precision-Tuned", "Recall-Tuned", "F1-Tuned",
           "PR-AUC", "Accuracy"]

        # Writing to the csv will occur via dicts; open DictWriter for this task: 
        res_csv = csv.DictWriter(results, columns)
        # Writing the cols
        res_csv.writeheader()

        # Needed for feature analysis later
        rf_model = lr_model = adab_model = svm_model = None

        "THIS is for SMOTE_NC; It must be told which columns are categoritcal so that it will not blend those features"
        continuous = ["BMI", "MentHlth", "PhysHlth"]
        categorical = []
        for column in X_train.columns: 
            if column not in continuous: 
                categorical.append(column)

        for method in imbalance_methods: 
            for model in models:
                # resetting settings for ML Model building
                print(f"Running {model} with {method}...", flush=True)
                class_weight = None
                temp_X, temp_y = X_train, y_train

                if method == "UnderSampling": 
                    temp_X, temp_y = RandomUnderSampler(random_state=42).fit_resample(X_train, y_train)
                elif method == "OverSampling": 
                    temp_X, temp_y = RandomOverSampler(random_state=42).fit_resample(X_train, y_train)
                elif method == "SMOTE_NC": 
                    temp_X, temp_y = SMOTENC(categorical_features=categorical, random_state=42).fit_resample(X_train, y_train)
                elif method == "ClassWeights": 
                    class_weight="balanced"
                # If "None" is the balancing method, then don't apply any method

                curr_model = Build_ML_Model(model, temp_X, temp_y, X_val, y_val, class_weight)
                # Training the model
                curr_model.fit(temp_X, temp_y)
                # Evaluating the results; saving results to results.csv
                row = evaluation(X_val, y_val, model, curr_model, method)
                # Appending information to the csv
                res_csv.writerow(row)

                # Saving the trained classifiers for feature analysis
                if model == "RandomForest":
                    rf_model = curr_model
                elif model == "LogisticRegression":
                    lr_model = curr_model
                elif model == "AdaBoost":
                    adab_model = curr_model
                elif model == "LinearSVM":
                    svm_model = curr_model
                

        # The dummy classifier 
        curr_model = Build_ML_Model("Dummy", X_train, y_train, X_val, y_val, class_weight)
        curr_model.fit(X_train, y_train)
        row = evaluation(X_val, y_val, "Dummy", curr_model, "None")
        res_csv.writerow(row)

        # Performing feature analysis
        feature_analysis(X_train, y_train, X_val, y_val,
            rf_model, lr_model, adab_model, svm_model)


if __name__ == "__main__":
    main()