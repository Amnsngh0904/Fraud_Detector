import pickle
from pyspark.ml.feature import VectorAssembler
import pandas as pd

def load_model():
    with open("../models/iforest_model.pkl", "rb") as f:
        return pickle.load(f)

def score_new_data(df, model):
    assembler = VectorAssembler(
        inputCols=["amt", "merchant_txn_count", "txn_velocity"],
        outputCol="features"
    )
    df_feat = assembler.transform(df).select("features", "merchant", "amt", "cc_num", "txn_velocity")

    pandas_df = df_feat.toPandas()
    X = list(pandas_df["features"])
    pandas_df["anomaly_score"] = model.decision_function(X)
    pandas_df["is_anomaly"] = model.predict(X)  # -1 = anomaly, 1 = normal

    anomalies = pandas_df[pandas_df["is_anomaly"] == -1].sort_values(by="anomaly_score")
    anomalies.to_csv("../data/flagged_transactions.csv", index=False)

    print(f"Flagged {len(anomalies)} anomalies.")
    return anomalies

if __name__ == "__main__":
    from data_ingest import load_data
    from feature_engineer import engineer_features

    df = load_data("../data/credit_card_transactions.csv").limit(5000)  # simulate stream
    df = engineer_features(df)
    model = load_model()
    anomalies = score_new_data(df, model)
    print(anomalies.head())
