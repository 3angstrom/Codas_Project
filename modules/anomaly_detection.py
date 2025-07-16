import streamlit as st

def show(sensor_df):
    st.subheader("📈 Anomaly Detection")
    #st.info("This is a placeholder. Feature trend plots will be shown here.")

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import zscore
from collections import defaultdict

def detect_deviation_by_feature_day(df, feature, date, z_thresh=2.5, log_anomalies=True):
    date_str = pd.to_datetime(date).strftime('%Y-%m-%d')
    df_day = df[df['timestamp'].dt.date == pd.to_datetime(date).date()].copy()
    if df_day.empty:
        st.warning(f"No data available for {date_str}")
        return

    df_day['timestamp'] = pd.to_datetime(df_day['timestamp'])

    df_hourly = (
        df_day
        .groupby(['node_id', pd.Grouper(key='timestamp', freq='1h')])[feature]
        .mean()
        .reset_index()
    )

    df_pivot = df_hourly.pivot(index='timestamp', columns='node_id', values=feature).ffill().bfill().dropna(how='all')
    df_pivot = df_pivot.apply(pd.to_numeric, errors='coerce')

    if df_pivot.shape[0] < 2 or df_pivot.shape[1] < 2:
        st.warning(f"Not enough data for anomaly detection on {date_str}")
        return

    z_scores = df_pivot.apply(lambda row: zscore(row, nan_policy='omit'), axis=1, result_type='expand')
    z_scores.columns = df_pivot.columns
    outlier_flags = z_scores.abs() > z_thresh
    node_outlier_counts = outlier_flags.sum()

    # Log anomalies if enabled
    if log_anomalies:
        for node in node_outlier_counts[node_outlier_counts > 0].index:
            st.session_state.anomaly_log[node].append((pd.to_datetime(date).date(), feature))

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(outlier_flags.T, cmap='Reds', cbar=False, xticklabels=2, yticklabels=True,
                linewidths=0.3, linecolor='gray', ax=ax)
    ax.set_title(f'Outlier Map: {feature} on {date_str} (Z > {z_thresh})')
    st.pyplot(fig)


def show(df):
    st.title("🚨 Anomaly Detection")

    st.markdown("""
    Detect anomalies in sensor readings using Z-score-based deviation analysis.
    Select a feature and date to visualize outlier behavior across nodes.
    """)

    # Initialize session state
    if 'anomaly_log' not in st.session_state:
        st.session_state.anomaly_log = defaultdict(list)

    # Reset option
    if st.checkbox("🔄 Reset anomaly log before running", value=False):
        st.session_state.anomaly_log = defaultdict(list)
        st.success("Anomaly log has been cleared.")

    # Accumulate toggle
    log_anomalies = st.checkbox("📌 Accumulate anomalies across runs", value=True)

    # Feature and date selectors
    features = df.columns[df.columns.str.startswith((
        'humidity', 'temperature', 'pressure', 'CO2',
        'mass_conc', 'num_conc', 'particle_size'))].tolist()

    feature = st.selectbox("Select Feature", features)
    date = st.date_input("Select Date", value=df['timestamp'].dt.date.min())
    z_thresh = st.slider("Z-score Threshold", 1.5, 4.0, 2.5, 0.1)

    detect_deviation_by_feature_day(df, feature, date, z_thresh=z_thresh, log_anomalies=log_anomalies)

    # Display anomaly summaries
    if st.session_state.anomaly_log:
        st.subheader("📊 Anomaly Count per Node")

        flat_anomalies = [
            (node, dt, feat)
            for node, entries in st.session_state.anomaly_log.items()
            for (dt, feat) in entries
        ]
        anomalies_df = pd.DataFrame(flat_anomalies, columns=["node", "date", "feature"])

        anomaly_counts = anomalies_df["node"].value_counts()
        fig, ax = plt.subplots(figsize=(10, 4))
        anomaly_counts.plot(kind="bar", title="Anomaly Count per Node", ax=ax)
        st.pyplot(fig)

        st.subheader("📈 Deviation Counts by Node and Feature")
        node_feature_deviation = anomalies_df.groupby(["node", "feature"]).size().reset_index(name="count")
        pivot = node_feature_deviation.pivot(index="node", columns="feature", values="count").fillna(0)

        fig2, ax2 = plt.subplots(figsize=(14, 6))
        sns.heatmap(pivot, annot=True, cmap="Reds", fmt=".0f", ax=ax2)
        ax2.set_title("Deviation Counts by Node and Feature")
        st.pyplot(fig2)

        st.subheader("🧾 All Detected Anomalies")
        st.dataframe(anomalies_df.sort_values(by="date"))
