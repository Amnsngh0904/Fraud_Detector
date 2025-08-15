# import os
# from pyspark.sql import Window
# from pyspark.sql.functions import count, lag, unix_timestamp
# from data_ingest import load_data

# def engineer_features(df):
#     freq = df.groupBy("merchant").agg(count("*").alias("merchant_txn_count"))
#     df = df.join(freq, on="merchant", how="left")

#     w = Window.partitionBy("cc_num").orderBy("trans_date_trans_time")
#     df = df.withColumn("prev_ts", lag("trans_date_trans_time").over(w))
#     df = df.withColumn("txn_velocity",
#                        unix_timestamp("trans_date_trans_time") - unix_timestamp("prev_ts"))

#     df = df.fillna({"txn_velocity": 999999})

#     return df

# if __name__ == "__main__":
#     base_dir = os.path.dirname(__file__)
#     file_path = os.path.abspath(os.path.join(base_dir, "../data/train.csv"))

#     if not os.path.exists(file_path):
#         raise FileNotFoundError(f"❌ File not found: {file_path}")

#     df = load_data(file_path)
#     df = engineer_features(df)
#     print("✅ Engineered feature sample:")
#     df.show(5)
import os
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import count, lag, unix_timestamp
from data_ingest import load_data

def engineer_features(df):
    # Transaction count per merchant
    freq = df.groupBy("merchant").agg(count("*").alias("merchant_txn_count"))
    df = df.join(freq, on="merchant", how="left")

    # Transaction velocity per customer
    w = Window.partitionBy("cc_num").orderBy("trans_date_trans_time")
    df = df.withColumn("prev_ts", lag("trans_date_trans_time").over(w))
    df = df.withColumn(
        "txn_velocity",
        unix_timestamp("trans_date_trans_time") - unix_timestamp("prev_ts")
    )

    # Fill missing velocity values for first transaction
    df = df.fillna({"txn_velocity": 999999})

    return df

if __name__ == "__main__":
    spark = SparkSession.builder.appName("FeatureEngineering").getOrCreate()

    base_dir = os.path.dirname(__file__)
    input_file = os.path.abspath(os.path.join(base_dir, "../data/credit_card_transactions.csv"))
    output_file = os.path.abspath(os.path.join(base_dir, "../data/processed_data.parquet"))

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"❌ File not found: {input_file}")

    # Load raw data
    df = load_data(input_file)

    # Apply feature engineering
    df = engineer_features(df)

    # Save processed dataset for training/splitting
    df.write.mode("overwrite").parquet(output_file)

    print(f"✅ Processed data saved to {output_file}")
    df.show(5, truncate=False)
