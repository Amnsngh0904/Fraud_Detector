# import os
# import pickle
# from pyspark.sql.functions import col
# from feature_engineer import engineer_features
# from data_ingest import load_data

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

# def predict_anomalies(model_path, test_data_path, output_path):
#     # Load trained model
#     with open(model_path, "rb") as f:
#         model = pickle.load(f)

#     # Load test data
#     df = load_data(test_data_path)

#     # Fraud distribution check
#     fraud_counts = df.groupBy("is_fraud").count().collect()
#     print("\nFraud distribution in test data:")
#     for row in fraud_counts:
#         print(f"Label {row['is_fraud']}: {row['count']} rows")

#     fraud_rate = df.filter(col("is_fraud") == 1).count() / df.count()
#     if fraud_rate < 0.005:
#         print("⚠️ Warning: Fraud rate is extremely low in test set.")

#     # Apply feature engineering
#     df = engineer_features(df)

#     # Convert to Pandas for sklearn
#     pandas_df = df.select("merchant", "amt", "merchant_txn_count", "txn_velocity").toPandas()
#     X = pandas_df[["amt", "merchant_txn_count", "txn_velocity"]].values

#     # Predict anomalies (-1 = anomaly, 1 = normal)
#     pandas_df["anomaly_flag"] = model.predict(X)

#     # Add reason codes for anomalies only
#     pandas_df["reason"] = pandas_df.apply(
#         lambda row: generate_reason_codes(row) if row["anomaly_flag"] == -1 else "",
#         axis=1
#     )

#     # Save predictions
#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     pandas_df.to_csv(output_path, index=False)

#     print(f"\n✅ Predictions saved to {output_path}")

# if __name__ == "__main__":
#     base_dir = os.path.dirname(__file__)
#     model_file = os.path.join(base_dir, "../models/iforest_model.pkl")
#     test_file = os.path.join(base_dir, "../data/test.parquet")  # Updated to parquet
#     output_file = os.path.join(base_dir, "../data/predictions.csv")

#     predict_anomalies(model_file, test_file, output_file)

import os
import pickle
from pyspark.sql.functions import col
from feature_engineer import engineer_features
from data_ingest import load_data

# Reason code generator
def generate_reason_codes(row):
    reasons = []
    if row["amt"] > 10000:
        reasons.append("High transaction amount")
    if row["txn_velocity"] < 60:  # less than a minute between transactions
        reasons.append("Unusual velocity")
    if row["merchant_txn_count"] > 1000:
        reasons.append("Merchant unusually active")
    return ", ".join(reasons) if reasons else "Pattern deviation"

def predict_anomalies(model_path, test_data_path, output_path):
    # Load trained model
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Load test data
    df = load_data(test_data_path)

    # Fraud distribution check
    fraud_counts = df.groupBy("is_fraud").count().collect()
    print("\nFraud distribution in test data:")
    for row in fraud_counts:
        print(f"Label {row['is_fraud']}: {row['count']} rows")

    fraud_rate = df.filter(col("is_fraud") == 1).count() / df.count()
    if fraud_rate < 0.005:
        print("⚠️ Warning: Fraud rate is extremely low in test set.")

    # Apply feature engineering
    df = engineer_features(df)

    # Convert to Pandas for sklearn
    pandas_df = df.select("merchant", "amt", "merchant_txn_count", "txn_velocity").toPandas()
    X = pandas_df[["amt", "merchant_txn_count", "txn_velocity"]].values

    # Predict anomalies (-1 = anomaly, 1 = normal)
    pandas_df["anomaly_flag"] = model.predict(X)

    # Add reason column for all rows (not just anomalies)
    pandas_df["reason"] = pandas_df.apply(generate_reason_codes, axis=1)

    # Save predictions
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pandas_df.to_csv(output_path, index=False)

    print(f"\n✅ Predictions saved to {output_path}")

if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    model_file = os.path.join(base_dir, "../models/iforest_model.pkl")
    test_file = os.path.join(base_dir, "../data/test.parquet")  # Updated to parquet
    output_file = os.path.join(base_dir, "../data/predictions.csv")

    predict_anomalies(model_file, test_file, output_file)