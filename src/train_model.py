# import os
# import pickle
# from pyspark.sql import SparkSession
# from pyspark.sql.functions import col
# from sklearn.ensemble import IsolationForest
# from feature_engineer import engineer_features
# from data_ingest import load_data

# spark = SparkSession.builder.getOrCreate()
# df = spark.read.parquet("/Users/amansingh/Documents/ML/Fraud_detection/data/train.parquet")
# df.printSchema()

# # Reason code generator
# def generate_reason_codes(row):
#     reasons = []
#     if row["amt"] > 10000:
#         reasons.append("High transaction amount")
#     if row["txn_velocity"] < 60:  # less than a minute between transactions
#         reasons.append("Unusual velocity")
#     if row["merchant_txn_count"] > 1000:
#         reasons.append("Merchant unusually active")
#     return ", ".join(reasons) if reasons else "Pattern deviation"

# def train_model(train_data_path, model_output_path):
#     # Load training data
#     df = load_data(train_data_path)

#     # Fraud distribution check
#     fraud_counts = df.groupBy("is_fraud").count().collect()
#     print("\nFraud distribution in training data:")
#     for row in fraud_counts:
#         print(f"Label {row['is_fraud']}: {row['count']} rows")

#     fraud_rate = df.filter(col("is_fraud") == 1).count() / df.count()
#     if fraud_rate < 0.005:
#         print("⚠️ Warning: Fraud rate is extremely low. Model may struggle to detect anomalies.")

#     # Feature engineering
#     df = engineer_features(df)

#     # Convert to Pandas
#     pandas_df = df.select("amt", "merchant_txn_count", "txn_velocity").toPandas()

#     # Train Isolation Forest
#     model = IsolationForest(contamination=0.01, random_state=42)
#     model.fit(pandas_df.values)

#     # Save model
#     os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
#     with open(model_output_path, "wb") as f:
#         pickle.dump(model, f)

#     print(f"\n✅ Model saved to {model_output_path}")

# if __name__ == "__main__":
#     base_dir = os.path.dirname(__file__)
#     train_file = os.path.join(base_dir, "../data/train.parquet")  # Updated to parquet
#     model_file = os.path.join(base_dir, "../models/iforest_model.pkl")

#     train_model(train_file, model_file)

# import pandas as pd
# import joblib
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report

# # Load the training data
# train_df = pd.read_parquet("data/train.parquet")

# # Define reason code logic
# def get_reason_code(row):
#     reasons = []
#     if row["amt"] > 10000:
#         reasons.append("High transaction amount")
#     if row["txn_velocity"] < 60:  # less than a minute between transactions
#         reasons.append("Unusual velocity")
#     if row["merchant_txn_count"] > 1000:
#         reasons.append("Merchant unusually active")
#     return ", ".join(reasons) if reasons else "Pattern deviation"
    
#     return ", ".join(reasons) if reasons else "No anomaly detected"

# # Create reason code column for training data (optional for model but good for reference)
# train_df["reason_code"] = train_df.apply(get_reason_code, axis=1)

# # Features & target
# X = train_df.drop(columns=["is_fraud", "reason_code"])
# X = X.select_dtypes(include=["number"])
# y = train_df["is_fraud"]

# # Split into train and validation
# X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# # Train model
# model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
# model.fit(X_train, y_train)

# # Save model and reason code logic
# joblib.dump(model, "models/fraud_model.pkl")
# joblib.dump(get_reason_code, "models/reason_code_fn.pkl")  # store function for later use

# # Evaluate
# y_pred = model.predict(X_val)
# print(classification_report(y_val, y_pred))
# print("✅ Model and reason code function saved.")


import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_recall_curve

# -------------------------
# Load the training data
# -------------------------
train_df = pd.read_parquet("data/train.parquet")

# -------------------------
# Reason code logic
# -------------------------
def get_reason_code(row):
    reasons = []
    if row["amt"] > 10000:
        reasons.append("High transaction amount")
    if row.get("txn_velocity", 9999) < 60:  # less than a minute between transactions
        reasons.append("Unusual velocity")
    if row.get("merchant_txn_count", 0) > 1000:
        reasons.append("Merchant unusually active")
    return ", ".join(reasons) if reasons else "Pattern deviation"

# Attach reason codes (optional, for explainability)
train_df["reason_code"] = train_df.apply(get_reason_code, axis=1)

# -------------------------
# Feature engineering: numeric only
# -------------------------
X = train_df.drop(columns=["is_fraud", "reason_code"])
X = X.select_dtypes(include=["number"]).fillna(0)  # ensure numeric matrix
y = train_df["is_fraud"]

# -------------------------
# Train/val split
# -------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------
# Model: more estimators + balanced class weights
# -------------------------
model = RandomForestClassifier(
    n_estimators=600,              # more trees → better minority recall
    max_depth=None,
    min_samples_leaf=2,           # reduce overfitting to majority
    class_weight="balanced",      # weight inversely proportional to class frequency
    n_jobs=-1,
    random_state=42
)
model.fit(X_train, y_train)

# -------------------------
# Threshold tuning for recall
# -------------------------
y_val_prob = model.predict_proba(X_val)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_val, y_val_prob)

target_recall = 0.80  # aim for 80% recall
idx = np.where(recall >= target_recall)[0][-1]
best_threshold = thresholds[max(idx-1, 0)]

# Apply tuned threshold
y_val_pred = (y_val_prob >= best_threshold).astype(int)

print(f"Chosen threshold for target recall={target_recall}: {best_threshold:.4f}")
print(classification_report(y_val, y_val_pred, digits=3))

# -------------------------
# Save model, reason code fn, and threshold
# -------------------------
joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(get_reason_code, "models/reason_code_fn.pkl")
joblib.dump(best_threshold, "models/decision_threshold.pkl")

print("✅ Model, threshold, and reason code function saved.")
