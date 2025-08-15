# import pandas as pd
# from sklearn.model_selection import train_test_split
# import os

# # Paths
# base_dir = os.path.dirname(__file__)
# data_file = os.path.join(base_dir, "../data/credit_card_transactions.csv")

# if not os.path.exists(data_file):
#     raise FileNotFoundError(f"❌ File not found: {data_file}")

# # Load and split
# df = pd.read_csv(data_file)
# train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

# # Save splits
# train_df.to_csv(os.path.join(base_dir, "../data/train.csv"), index=False)
# test_df.to_csv(os.path.join(base_dir, "../data/test.csv"), index=False)

# print("✅ Data split complete: train.csv and test.csv saved.")


from pyspark.sql import SparkSession
from pyspark.sql.functions import col
import sys

# -----------------------
# Create Spark Session
# -----------------------
spark = SparkSession.builder \
    .appName("Stratified Train-Test Split") \
    .getOrCreate()

# -----------------------
# Load Data
# -----------------------
input_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed_data.parquet"
train_path = sys.argv[2] if len(sys.argv) > 2 else "data/train.parquet"
test_path = sys.argv[3] if len(sys.argv) > 3 else "data/test.parquet"

df = spark.read.parquet(input_path)

# -----------------------
# Check Fraud Class Distribution
# -----------------------
fraud_counts = df.groupBy("is_fraud").count().collect()
total_count = df.count()
fraud_rate = {row["is_fraud"]: row["count"] / total_count for row in fraud_counts}
print(f"Fraud distribution in full dataset: {fraud_rate}")

# -----------------------
# Stratified Sampling
# -----------------------
fractions = {0: 0.8, 1: 0.8}  # 80% train, 20% test for each label
train_df = df.sampleBy("is_fraud", fractions=fractions, seed=42)
test_df = df.subtract(train_df)

# -----------------------
# Save Outputs
# -----------------------
train_df.write.mode("overwrite").parquet(train_path)
test_df.write.mode("overwrite").parquet(test_path)

# -----------------------
# Check Fraud Distribution After Split
# -----------------------
train_counts = train_df.groupBy("is_fraud").count().collect()
test_counts = test_df.groupBy("is_fraud").count().collect()

print("\nFraud distribution in train:")
for row in train_counts:
    print(f"Label {row['is_fraud']}: {row['count']} rows")

print("\nFraud distribution in test:")
for row in test_counts:
    print(f"Label {row['is_fraud']}: {row['count']} rows")

spark.stop()
