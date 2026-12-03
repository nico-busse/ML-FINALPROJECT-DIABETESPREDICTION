import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("diabetes_binary_health_indicators_BRFSS2015.csv")

"Cleaning up the dataset"

# Approx. half features are binary
binary = [0,1]

# We can test the different ranges to see how they impact accuracy
non_bin_feats = { 
    "BMI" : (10, 70),
    "GenHlth" : (1, 5),
    "MentHlth" : (0, 30),
    "PhysHlth" : (0, 30),
    "Age" : (1, 13),
    "Education" : (1, 6),
    "Income" : (1, 8)
}

# Cleaning up items for binary features (and also the labels for each item, so that they're definitely binary)

binary_features = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", 
                   "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
                   "DiffWalk", "Sex", "Diabetes_binary"]

for feature in binary_features:
    valid_features = df[feature].isin(binary)
    df = df[valid_features]

# Cleaning up the rest of the features (running under the assumption that all vals are numerical)

for feature, (_min, _max) in non_bin_feats.items():
    valid_features = df[feature].between(_min, _max)
    df = df[valid_features]

# Splitting the dataset between the features and the labels for each item
features = df.drop(columns="Diabetes_binary")
labels = df["Diabetes_binary"]

"Adding extra features before creating testing and validation sets"
"These features indicate high amounts of physical or mental health"

features["PoorPhysHealth"] = df["PhysHealth"].between(15, 30).asType(int)
features["PoorMentHealth"] = df["MentHealth"].between(15, 30).asType(int)

# Creating the testing set 
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.15, stratify=labels, random_state=42
)

# Creating the validation set 
features = X_train
labels = y_train

X_train, val_train, y_train, val_test = train_test_split(
    features, labels, test_size=0.15, stratify=labels, random_state=42
)

# Feature Engineering

# Scaling non-binary features
for feature in non_bin_feats: 
    scaler = StandardScaler().fit_transform(X_train[[feature]])
    X_train[feature] = scaler
    