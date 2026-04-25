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
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Fraud Risk Radar",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_predictions(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def detect_reason_column(dataframe: pd.DataFrame) -> str | None:
    for col in ["reasons", "reason", "reason_code"]:
        if col in dataframe.columns:
            return col
    return None


def add_theme() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

            :root {
                --bg: #f9f7f3;
                --panel: #fffdf8;
                --ink: #14213d;
                --muted: #5f6472;
                --risk: #d7263d;
                --safe: #2a9d8f;
                --accent: #f4a261;
                --line: #e6dfd4;
            }

            .stApp {
                background:
                    radial-gradient(circle at 8% 6%, rgba(244, 162, 97, 0.22), transparent 36%),
                    radial-gradient(circle at 92% 12%, rgba(42, 157, 143, 0.14), transparent 32%),
                    linear-gradient(180deg, #fffefb 0%, var(--bg) 100%);
                color: var(--ink);
                font-family: 'IBM Plex Sans', sans-serif;
            }

            h1, h2, h3, .hero-title {
                font-family: 'Space Grotesk', sans-serif;
                color: var(--ink);
            }

            .hero {
                border: 1px solid var(--line);
                background: linear-gradient(120deg, #fffdf8 0%, #fff4e7 55%, #e9f8f4 100%);
                border-radius: 18px;
                padding: 20px 24px;
                margin-bottom: 14px;
                animation: riseIn 0.55s ease-out;
            }

            .hero-title {
                font-size: 2rem;
                font-weight: 700;
                margin-bottom: 0.2rem;
                letter-spacing: 0.2px;
            }

            .hero-subtitle {
                color: var(--muted);
                font-size: 0.98rem;
                margin: 0;
            }

            .metric-card {
                background: var(--panel);
                border: 1px solid var(--line);
                border-radius: 16px;
                padding: 14px 16px;
                box-shadow: 0 8px 24px rgba(20, 33, 61, 0.05);
                animation: riseIn 0.45s ease-out;
            }

            .metric-label {
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                color: var(--muted);
                margin-bottom: 5px;
            }

            .metric-value {
                font-size: 1.65rem;
                font-weight: 700;
                color: var(--ink);
                line-height: 1.15;
            }

            .metric-risk {
                color: var(--risk);
            }

            .metric-safe {
                color: var(--safe);
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #fffaf2 0%, #fffdf8 100%);
                border-right: 1px solid var(--line);
            }

            [data-testid="stTabs"] [role="tablist"] {
                gap: 8px;
            }

            [data-testid="stTabs"] [role="tab"] {
                color: var(--ink) !important;
                opacity: 1 !important;
                background: rgba(255, 253, 248, 0.72);
                border: 1px solid var(--line);
                border-radius: 10px 10px 0 0;
                padding: 8px 14px;
            }

            [data-testid="stTabs"] [role="tab"]:hover {
                color: var(--ink) !important;
                background: #fff8ef;
            }

            [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
                color: var(--risk) !important;
                background: #fff4e7;
                border-bottom-color: #fff4e7;
                font-weight: 700;
            }

            [data-testid="stTabContent"] {
                animation: riseIn 0.35s ease-out;
            }

            @keyframes riseIn {
                from {
                    opacity: 0;
                    transform: translateY(7px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }

            @media (max-width: 900px) {
                .hero-title {
                    font-size: 1.45rem;
                }
                .metric-value {
                    font-size: 1.35rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_block(label: str, value: str, class_name: str = "") -> str:
    return (
        f"<div class='metric-card'>"
        f"<div class='metric-label'>{label}</div>"
        f"<div class='metric-value {class_name}'>{value}</div>"
        f"</div>"
    )


base_dir = os.path.dirname(__file__)
data_file = os.path.join(base_dir, "../data/predictions.csv")
df = load_predictions(data_file)

add_theme()

if "trans_date_trans_time" in df.columns:
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")

if "anomaly_flag" not in df.columns:
    st.error("Column 'anomaly_flag' is required in predictions.csv.")
    st.stop()

if "amt" in df.columns:
    df["amt"] = pd.to_numeric(df["amt"], errors="coerce")

reason_col = detect_reason_column(df)
df["risk_label"] = df["anomaly_flag"].map({-1: "Fraud", 1: "Normal"}).fillna("Unknown")

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">Fraud Risk Radar</div>
        <p class="hero-subtitle">
            Interactive monitoring for anomaly predictions with merchant-level and transaction-level drilldowns.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Filter Controls")

working_df = df.copy()

if "merchant" in working_df.columns:
    merchants = sorted(working_df["merchant"].dropna().unique().tolist())
    selected_merchants = st.sidebar.multiselect(
        "Merchant",
        options=merchants,
        default=merchants[:25],
        help="Showing top 25 merchants by default for speed and clarity.",
    )
    if selected_merchants:
        working_df = working_df[working_df["merchant"].isin(selected_merchants)]

if "amt" in working_df.columns and not working_df["amt"].dropna().empty:
    amt_min = float(working_df["amt"].min())
    amt_max = float(working_df["amt"].max())
    amount_range = st.sidebar.slider(
        "Amount Range",
        min_value=amt_min,
        max_value=amt_max,
        value=(amt_min, amt_max),
    )
    working_df = working_df[
        (working_df["amt"] >= amount_range[0]) & (working_df["amt"] <= amount_range[1])
    ]

risk_filter = st.sidebar.multiselect(
    "Risk Type",
    options=["Fraud", "Normal", "Unknown"],
    default=["Fraud", "Normal"],
)
if risk_filter:
    working_df = working_df[working_df["risk_label"].isin(risk_filter)]

if "trans_date_trans_time" in working_df.columns and working_df["trans_date_trans_time"].notna().any():
    min_date = working_df["trans_date_trans_time"].min().date()
    max_date = working_df["trans_date_trans_time"].max().date()
    date_range = st.sidebar.date_input("Date Window", value=[min_date, max_date])
    if len(date_range) == 2:
        start_date, end_date = date_range
        working_df = working_df[
            (working_df["trans_date_trans_time"].dt.date >= start_date)
            & (working_df["trans_date_trans_time"].dt.date <= end_date)
        ]

if reason_col:
    reasons = sorted(working_df[reason_col].dropna().astype(str).unique().tolist())
    selected_reasons = st.sidebar.multiselect("Reason Tags", options=reasons)
    if selected_reasons:
        working_df = working_df[working_df[reason_col].astype(str).isin(selected_reasons)]

if working_df.empty:
    st.warning("No records match the selected filters. Adjust filters to continue.")
    st.stop()

total_rows = len(working_df)
fraud_rows = int((working_df["anomaly_flag"] == -1).sum())
normal_rows = int((working_df["anomaly_flag"] == 1).sum())
fraud_rate = (fraud_rows / total_rows) * 100 if total_rows else 0.0
avg_amt = working_df["amt"].mean() if "amt" in working_df.columns else float("nan")

m1, m2, m3, m4 = st.columns(4)
m1.markdown(metric_block("Filtered Transactions", f"{total_rows:,}"), unsafe_allow_html=True)
m2.markdown(metric_block("Fraud Alerts", f"{fraud_rows:,}", "metric-risk"), unsafe_allow_html=True)
m3.markdown(metric_block("Normal Transactions", f"{normal_rows:,}", "metric-safe"), unsafe_allow_html=True)
m4.markdown(metric_block("Fraud Rate", f"{fraud_rate:.2f}%"), unsafe_allow_html=True)

if "amt" in working_df.columns:
    st.caption(f"Average transaction amount in current view: ${avg_amt:,.2f}")

overview_tab, risk_tab, table_tab = st.tabs(["Overview", "Risk Explorer", "Transactions"])

with overview_tab:
    c1, c2 = st.columns([1, 1])

    pie_df = working_df["risk_label"].value_counts().reset_index()
    pie_df.columns = ["risk_label", "count"]
    fig_pie = px.pie(
        pie_df,
        names="risk_label",
        values="count",
        hole=0.55,
        color="risk_label",
        color_discrete_map={"Fraud": "#d7263d", "Normal": "#2a9d8f", "Unknown": "#6c757d"},
    )
    fig_pie.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
    c1.plotly_chart(fig_pie, use_container_width=True)

    if "amt" in working_df.columns:
        fig_hist = px.histogram(
            working_df,
            x="amt",
            color="risk_label",
            nbins=40,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map={"Fraud": "#d7263d", "Normal": "#2a9d8f", "Unknown": "#6c757d"},
        )
        fig_hist.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
        c2.plotly_chart(fig_hist, use_container_width=True)

    if "merchant" in working_df.columns:
        fraud_only = working_df[working_df["anomaly_flag"] == -1]
        if not fraud_only.empty:
            top_merchants = (
                fraud_only["merchant"].value_counts().head(12).rename_axis("merchant").reset_index(name="count")
            )
            fig_top = px.bar(
                top_merchants,
                x="count",
                y="merchant",
                orientation="h",
                color="count",
                color_continuous_scale="OrRd",
                title="Top Merchants by Fraud Alerts",
            )
            fig_top.update_layout(yaxis=dict(categoryorder="total ascending"), margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_top, use_container_width=True)

with risk_tab:
    if all(col in working_df.columns for col in ["amt", "txn_velocity", "merchant_txn_count"]):
        fig_scatter = px.scatter(
            working_df,
            x="txn_velocity",
            y="amt",
            color="risk_label",
            size="merchant_txn_count",
            size_max=20,
            hover_data=[col for col in ["merchant", "merchant_txn_count", "txn_velocity", "amt"] if col in working_df.columns],
            color_discrete_map={"Fraud": "#d7263d", "Normal": "#2a9d8f", "Unknown": "#6c757d"},
            title="Amount vs Velocity Bubble Map",
        )
        fig_scatter.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
        st.plotly_chart(fig_scatter, use_container_width=True)

    if "amt" in working_df.columns:
        fig_box = px.box(
            working_df,
            x="risk_label",
            y="amt",
            color="risk_label",
            color_discrete_map={"Fraud": "#d7263d", "Normal": "#2a9d8f", "Unknown": "#6c757d"},
            title="Transaction Amount Distribution by Risk Type",
            points="outliers",
        )
        fig_box.update_layout(margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

with table_tab:
    st.subheader("Filtered Transactions")
    display_columns = [
        col
        for col in [
            "trans_date_trans_time",
            "merchant",
            "amt",
            "merchant_txn_count",
            "txn_velocity",
            "anomaly_flag",
            reason_col,
        ]
        if col and col in working_df.columns
    ]

    display_df = working_df.copy()
    if "amt" in display_df.columns:
        display_df["amt"] = display_df["amt"].round(2)

    st.dataframe(display_df[display_columns], use_container_width=True, height=440)

    st.download_button(
        label="Download Filtered Data (CSV)",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_fraud_view.csv",
        mime="text/csv",
    )
