import streamlit as st
import pandas as pd
import sqlite3
from utils.db import get_connection

@st.cache_resource(show_spinner="🔄 Merging sensor tables...", ttl=3600)
def load_and_merge_sensor_data():
    conn = get_connection()
    try:
        measurements = pd.read_sql("SELECT * FROM measurements", conn, parse_dates=["timestamp"])
        measurements.rename(columns={"id": "measurement_id", "sensor_id": "node_id"}, inplace=True)

        bme680 = pd.read_sql("SELECT * FROM sensor_bme680", conn)
        sps30 = pd.read_sql("SELECT * FROM sensor_sps30", conn)
        scd30 = pd.read_sql("SELECT * FROM sensor_scd30", conn)

        for df in [bme680, sps30, scd30]:
            if 'id' in df.columns:
                df.drop(columns=['id'], inplace=True)

        merged = pd.merge(measurements, bme680, on="measurement_id", how="left")
        merged = pd.merge(merged, scd30, on="measurement_id", how="left", suffixes=("", "_scd30"))
        merged = pd.merge(merged, sps30, on="measurement_id", how="left")

        merged['timestamp'] = pd.to_datetime(merged['timestamp'])
        return merged.sort_values("timestamp")
    except Exception as e:
        st.error(f"❌ Error merging tables: {e}")
        return pd.DataFrame()

def main():
    st.set_page_config(page_title="Node Analysis Hub", layout="wide")
    st.title("📡 SensorScope - Node Analysis Hub")

    sensor_df = load_and_merge_sensor_data()
    if sensor_df.empty:
        st.error("No sensor data available. Check your database and try again.")
        return

    st.markdown("""
        This dashboard provides detailed analysis of sensor nodes, including trends, anomalies,
        clustering, and redundancy. Use the buttons below to explore each feature.
    """)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("📈 Feature Trend Viewer", use_container_width=True):
            st.session_state.analysis_page = "trend_viewer"
    with col2:
        if st.button("🚨 Anomaly Detection", use_container_width=True):
            st.session_state.analysis_page = "anomaly_detection"
    with col3:
        if st.button("🔗 Clustering Analysis", use_container_width=True):
            st.session_state.analysis_page = "clustering_analysis"
    with col4:
        if st.button("🧠 Redundancy Analysis", use_container_width=True):
            st.session_state.analysis_page = "redundancy_analysis"

    # Routing
    page = st.session_state.get("analysis_page", "trend_viewer")
    if page == "trend_viewer":
        from modules import trend_viewer
        trend_viewer.show(sensor_df)
    elif page == "anomaly_detection":
        from modules import anomaly_detection
        anomaly_detection.show(sensor_df)
    elif page == "clustering_analysis":
        from modules import clustering_analysis
        clustering_analysis.show(sensor_df)
    elif page == "redundancy_analysis":
        from modules import redundancy_analysis
        redundancy_analysis.show(sensor_df)

def show():
    main()