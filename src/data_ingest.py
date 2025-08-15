import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import to_timestamp

def load_data(file_path):
    spark = SparkSession.builder \
        .appName("FraudDetectionDataIngest") \
        .getOrCreate()

    df = spark.read.csv(file_path, header=True, inferSchema=True)

    if 'trans_date_trans_time' in df.columns:
        df = df.withColumn("trans_date_trans_time",
                           to_timestamp("trans_date_trans_time", "yyyy-MM-dd HH:mm:ss"))

    df = df.dropna(subset=["cc_num", "merchant", "category", "amt"])

    return df

if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    file_path = os.path.abspath(os.path.join(base_dir, "../data/train.csv"))

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")

    df = load_data(file_path)
    print("✅ Data sample:")
    df.show(5)
