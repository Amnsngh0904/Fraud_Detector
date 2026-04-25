# Credit Card Fraud Detection

## Overview
This project is a machine learning workflow for detecting potentially fraudulent credit card transactions. It combines:

- Data ingestion and feature engineering with PySpark
- Model training with scikit-learn
- Prediction outputs saved to CSV
- A Streamlit dashboard for fraud analysis and visualization

The repository already includes prepared data artifacts and model files so you can run the dashboard immediately.

## What This Project Does

- Loads raw transaction data from CSV
- Engineers fraud-relevant features such as:
  - Merchant transaction frequency
  - Transaction velocity per card
- Trains a classifier for fraud detection
- Stores model artifacts in the models directory
- Visualizes flagged transactions in an interactive Streamlit dashboard

## Project Structure

```text
Fraud_detection/
├── artifacts/
├── dashboard/
│   └── app.py
├── data/
│   ├── credit_card_transactions.csv
│   ├── predictions.csv
│   ├── processed_data.parquet/
│   ├── train.csv
│   ├── train.parquet/
│   ├── test.csv
│   └── test.parquet/
├── models/
│   ├── fraud_model.pkl
│   ├── iforest_model.pkl
│   ├── decision_threshold.pkl
│   └── reason_code_fn.pkl
└── src/
    ├── data_ingest.py
    ├── feature_engineer.py
    ├── split_data.py
    ├── train_model.py
    ├── predict.py
    └── infer_stream.py
```

## Local Setup

### 1. Clone and enter the project

```bash
git clone <your-repo-url>
cd Fraud_detection
```

### 2. Create and activate virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install pandas numpy scikit-learn joblib pyspark streamlit plotly pyarrow
```

### 4. Spark prerequisite

PySpark requires Java. Ensure Java is installed and available.

```bash
java -version
```

If needed, set JAVA_HOME (example for macOS):

```bash
export JAVA_HOME=$(/usr/libexec/java_home)
```

## Quick Start (Recommended)

The fastest way to use the project is to launch the dashboard using the included predictions file:

```bash
streamlit run dashboard/app.py
```

Then open the local URL shown in terminal (usually http://localhost:8501).

## Rebuild the Training Pipeline

Run from project root:

### 1. Feature engineering

```bash
python src/feature_engineer.py
```

This creates data/processed_data.parquet.

### 2. Train/test split (stratified)

```bash
python src/split_data.py data/processed_data.parquet data/train.parquet data/test.parquet
```

### 3. Train model

```bash
python src/train_model.py
```

This produces:

- models/fraud_model.pkl
- models/decision_threshold.pkl
- models/reason_code_fn.pkl

## Prediction and Dashboard Data

The dashboard reads:

- data/predictions.csv

If you regenerate predictions, ensure the output keeps fields expected by dashboard/app.py (merchant, amt, anomaly_flag, and optional date/reason columns).

## Current Script Status

The codebase currently contains both newer RandomForest-based training scripts and older IsolationForest-based inference scripts.

- Newer path: src/feature_engineer.py, src/split_data.py, src/train_model.py
- Legacy path: src/predict.py, src/infer_stream.py

If you are extending this project, align training and inference to the same model artifact format before production use.

## Troubleshooting

- PySpark startup issues:
  - Verify Java installation and JAVA_HOME.
- Streamlit dashboard not loading:
  - Confirm data/predictions.csv exists.
- Import errors:
  - Re-check activated virtual environment and package installation.

## Future Improvements

- Add a requirements.txt for reproducible installs
- Unify inference scripts with the RandomForest pipeline
- Add model evaluation metrics logging and experiment tracking
