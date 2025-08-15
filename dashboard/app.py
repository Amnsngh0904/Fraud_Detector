# import os
# import streamlit as st
# import pandas as pd
# import plotly.express as px

# # Page config
# st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
# st.title("💳 Credit Card Fraud Detection Dashboard")

# # Paths
# base_dir = os.path.dirname(__file__)
# data_file = os.path.join(base_dir, "../data/predictions.csv")

# # Load data
# df = pd.read_csv(data_file)

# # Parse dates if available
# if "trans_date_trans_time" in df.columns:
#     df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")

# # ---------------- Filters ----------------
# st.sidebar.header("🔍 Filters")

# merchant_filter = st.sidebar.selectbox("Merchant", options=["All"] + sorted(df["merchant"].dropna().unique()))
# if merchant_filter != "All":
#     df = df[df["merchant"] == merchant_filter]

# # Date range filter
# if "trans_date_trans_time" in df.columns:
#     min_date, max_date = df["trans_date_trans_time"].min(), df["trans_date_trans_time"].max()
#     date_range = st.sidebar.date_input("Date Range", value=[min_date, max_date])
#     if len(date_range) == 2:
#         start_date, end_date = date_range
#         df = df[(df["trans_date_trans_time"].dt.date >= start_date) & 
#                 (df["trans_date_trans_time"].dt.date <= end_date)]

# # Amount filter
# amt_min, amt_max = int(df["amt"].min()), int(df["amt"].max())
# amt_range = st.sidebar.slider("Amount Range", min_value=amt_min, max_value=amt_max, value=(amt_min, amt_max))
# df = df[(df["amt"] >= amt_range[0]) & (df["amt"] <= amt_range[1])]

# # ---------------- Summary ----------------
# col1, col2, col3 = st.columns(3)
# total_flagged = (df["anomaly_flag"] == -1).sum()
# total_normal = (df["anomaly_flag"] == 1).sum()
# col1.metric("🚨 Fraudulent Transactions", total_flagged)
# col2.metric("✅ Normal Transactions", total_normal)
# col3.metric("💰 Avg Amount (Fraud)", round(df[df["anomaly_flag"] == -1]["amt"].mean(), 2))

# st.markdown("---")

# # ---------------- Visualizations ----------------
# # Pie Chart: Fraud vs Normal
# st.subheader("🧮 Fraud vs Normal Distribution")
# fig_pie = px.pie(
#     df,
#     names=df["anomaly_flag"].map({-1: "Fraud", 1: "Normal"}),
#     title="Fraud vs Normal Transactions",
#     color=df["anomaly_flag"].map({-1: "Fraud", 1: "Normal"}),
#     color_discrete_map={"Fraud": "red", "Normal": "green"}
# )
# st.plotly_chart(fig_pie, use_container_width=True)

# # Bar Chart: Top merchants by fraud count
# st.subheader("🏦 Top Merchants (Fraud Cases)")
# fraud_merchants = df[df["anomaly_flag"] == -1]["merchant"].value_counts().reset_index()
# fraud_merchants.columns = ["merchant", "count"]
# fig_bar = px.bar(fraud_merchants.head(10), x="merchant", y="count", text="count", title="Top 10 Merchants by Fraud Count")
# fig_bar.update_traces(textposition="outside", marker_color="red")
# st.plotly_chart(fig_bar, use_container_width=True)

# # Heatmap: Merchant vs Avg Amount (Fraud Only)
# st.subheader("🔥 Fraud Amount Heatmap by Merchant")
# heatmap_data = df[df["anomaly_flag"] == -1].groupby("merchant")["amt"].mean().reset_index()
# fig_heat = px.density_heatmap(heatmap_data, x="merchant", y="amt", title="Avg Fraud Amount by Merchant")
# st.plotly_chart(fig_heat, use_container_width=True)

# # Timeline of flagged transactions
# if "trans_date_trans_time" in df.columns:
#     st.subheader("📅 Fraud Over Time")
#     timeline_df = df[df["anomaly_flag"] == -1].groupby(df["trans_date_trans_time"].dt.date).size().reset_index(name="count")
#     fig_timeline = px.line(timeline_df, x="trans_date_trans_time", y="count", title="Fraud Cases Over Time", markers=True)
#     st.plotly_chart(fig_timeline, use_container_width=True)

# # ---------------- Data Table ----------------
# st.markdown("### 📋 Fraudulent Transactions Data")
# st.dataframe(df[df["anomaly_flag"] == -1])


import os
import streamlit as st
import pandas as pd
import plotly.express as px

# Page config
st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
st.title("💳 Credit Card Fraud Detection Dashboard")

# Paths
base_dir = os.path.dirname(__file__)
data_file = os.path.join(base_dir, "../data/predictions.csv")

# Load data
df = pd.read_csv(data_file)

# Parse dates if available
if "trans_date_trans_time" in df.columns:
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")

# ---------------- Filters ----------------
st.sidebar.header("🔍 Filters")

# Merchant filter
merchant_filter = st.sidebar.selectbox("Merchant", options=["All"] + sorted(df["merchant"].dropna().unique()))
if merchant_filter != "All":
    df = df[df["merchant"] == merchant_filter]

# Date range filter
if "trans_date_trans_time" in df.columns:
    min_date, max_date = df["trans_date_trans_time"].min(), df["trans_date_trans_time"].max()
    date_range = st.sidebar.date_input("Date Range", value=[min_date, max_date])
    if len(date_range) == 2:
        start_date, end_date = date_range
        df = df[(df["trans_date_trans_time"].dt.date >= start_date) & 
                (df["trans_date_trans_time"].dt.date <= end_date)]

# Amount filter
amt_min, amt_max = int(df["amt"].min()), int(df["amt"].max())
amt_range = st.sidebar.slider("Amount Range", min_value=amt_min, max_value=amt_max, value=(amt_min, amt_max))
df = df[(df["amt"] >= amt_range[0]) & (df["amt"] <= amt_range[1])]

# Reasons filter (if column exists)
if "reasons" in df.columns:
    all_reasons = df["reasons"].dropna().unique().tolist()
    selected_reasons = st.sidebar.multiselect("Fraud Reasons", options=sorted(all_reasons), default=all_reasons)
    if selected_reasons:
        df = df[df["reasons"].isin(selected_reasons)]

# ---------------- Summary ----------------
col1, col2, col3 = st.columns(3)
total_flagged = (df["anomaly_flag"] == -1).sum()
total_normal = (df["anomaly_flag"] == 1).sum()
col1.metric("🚨 Fraudulent Transactions", total_flagged)
col2.metric("✅ Normal Transactions", total_normal)
col3.metric("💰 Avg Amount (Fraud)", round(df[df["anomaly_flag"] == -1]["amt"].mean(), 2))

st.markdown("---")

# ---------------- Visualizations ----------------
# Pie Chart: Fraud vs Normal
st.subheader("🧮 Fraud vs Normal Distribution")
fig_pie = px.pie(
    df,
    names=df["anomaly_flag"].map({-1: "Fraud", 1: "Normal"}),
    title="Fraud vs Normal Transactions",
    color=df["anomaly_flag"].map({-1: "Fraud", 1: "Normal"}),
    color_discrete_map={"Fraud": "red", "Normal": "green"}
)
st.plotly_chart(fig_pie, use_container_width=True)

# Bar Chart: Top merchants by fraud count
st.subheader("🏦 Top Merchants (Fraud Cases)")
fraud_merchants = df[df["anomaly_flag"] == -1]["merchant"].value_counts().reset_index()
fraud_merchants.columns = ["merchant", "count"]
fig_bar = px.bar(fraud_merchants.head(10), x="merchant", y="count", text="count", title="Top 10 Merchants by Fraud Count")
fig_bar.update_traces(textposition="outside", marker_color="red")
st.plotly_chart(fig_bar, use_container_width=True)

# Heatmap: Merchant vs Avg Amount (Fraud Only)
st.subheader("🔥 Fraud Amount Heatmap by Merchant")
heatmap_data = df[df["anomaly_flag"] == -1].groupby("merchant")["amt"].mean().reset_index()
fig_heat = px.density_heatmap(heatmap_data, x="merchant", y="amt", title="Avg Fraud Amount by Merchant")
st.plotly_chart(fig_heat, use_container_width=True)

# Timeline of flagged transactions
if "trans_date_trans_time" in df.columns:
    st.subheader("📅 Fraud Over Time")
    timeline_df = df[df["anomaly_flag"] == -1].groupby(df["trans_date_trans_time"].dt.date).size().reset_index(name="count")
    fig_timeline = px.line(timeline_df, x="trans_date_trans_time", y="count", title="Fraud Cases Over Time", markers=True)
    st.plotly_chart(fig_timeline, use_container_width=True)

# ---------------- Data Table ----------------
st.markdown("### 📋 Fraudulent Transactions Data")
# Define desired columns
cols_to_show = ["trans_date_trans_time", "cc_num", "merchant", "amt", "anomaly_flag", "reasons"]
# Keep only columns that exist in df
cols_to_show = [col for col in cols_to_show if col in df.columns]

if "reasons" in df.columns:
    cols_to_show.append("reasons")

st.dataframe(df[df["anomaly_flag"] == -1][cols_to_show])
