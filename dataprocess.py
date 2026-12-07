import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CSV_PATH = "diabetes_binary_health_indicators_BRFSS2015.csv"
N_ROWS = 15000  # set to None to keep every row

# We can test the different ranges to see how they impact accuracy
NON_BIN_FEATS = {
    "BMI": (10, 70),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}

BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex", "Diabetes_binary",
]


def load_and_split(csv_path=CSV_PATH, non_bin_feats=NON_BIN_FEATS,
                   n_rows=N_ROWS, random_state=42):
    """Clean, subsample, add features, split train/val/test, and scale.

    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    df = pd.read_csv(csv_path)

    # Keep only valid binary values (including the label)
    for feature in BINARY_FEATURES:
        df = df[df[feature].isin([0, 1])]

    # Keep only values inside the allowed ranges
    for feature, (_min, _max) in non_bin_feats.items():
        df = df[df[feature].between(_min, _max)]

    # Stratified subsample so the class ratio is preserved
    if n_rows is not None and len(df) > n_rows:
        df, _ = train_test_split(
            df, train_size=n_rows, stratify=df["Diabetes_binary"], random_state=random_state
        )

    features = df.drop(columns="Diabetes_binary").copy()
    labels = df["Diabetes_binary"]

    # Extra features: high amounts of poor physical / mental health days
    features["PoorPhysHealth"] = df["PhysHlth"].between(15, 30).astype(int)
    features["PoorMentHealth"] = df["MentHlth"].between(15, 30).astype(int)

    features["InactiveObese"] = (df["BMI"] >= 30) & (df["PhysActivity"] == 0).astype(int)
    features["LowIncomeNoHealthcare"] = ((df["Income"] <= 3) & (df["AnyHealthcare"] == 0)).astype(int)
    cardio_features = [
        "HighBP",
        "HighChol",
        "HeartDiseaseorAttack",
        "Stroke"
    ]
    features["CardioRiskCount"] = df[cardio_features].sum(axis=1).astype(int)

    # Test split, then validation split from the remainder
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        features, labels, test_size=0.15, stratify=labels, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15, stratify=y_trainval, random_state=random_state
    )
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()

    # Scale non-binary features: fit on train only, apply to all three
    cols = list(non_bin_feats)
    scaler = StandardScaler().fit(X_train[cols])
    for X in (X_train, X_val, X_test):
        X[cols] = scaler.transform(X[cols])

    return X_train, X_val, X_test, y_train, y_val, y_test