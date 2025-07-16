import streamlit as st

def show(sensor_df):
    st.subheader("📈 Feature Trend Viewer")
    #st.info("This is a placeholder. Feature trend plots will be shown here.")

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import timedelta


def show(sensor_df):
    st.subheader("📈 Feature Trend Viewer")
    st.markdown("""
    Select parameters below to visualize feature trends by sensor nodes.
    You can explore line plots, bar charts, heatmaps, or multi-day feature trends.
    """)

    available_features = [col for col in sensor_df.columns if col not in ['timestamp', 'node_id', 'measurement_id']]
    node_ids = sorted(sensor_df['node_id'].unique())
    min_date = sensor_df['timestamp'].dt.date.min()
    max_date = sensor_df['timestamp'].dt.date.max()

    with st.form("trend_form"):
        col1, col2 = st.columns(2)
        with col1:
            selected_feature = st.selectbox("Select feature", available_features)
            selected_nodes = st.multiselect("Select node(s)", node_ids, default=node_ids)
        with col2:
            selected_date = st.date_input("Select date", min_value=min_date, max_value=max_date, value=min_date)
            plot_type = st.selectbox("Plot type", ["Line", "Bar", "Heatmap", "Trend over days"])

        submitted = st.form_submit_button("Generate Plot")

    if not submitted:
        return

    # Filter by date and nodes
    df_day = sensor_df[(sensor_df['timestamp'].dt.date == selected_date) & sensor_df['node_id'].isin(selected_nodes)]
    if df_day.empty:
        st.warning(f"No data available for selected date: {selected_date} and nodes: {selected_nodes}")
        return

    if plot_type == "Line":
        plt.figure(figsize=(15, 6))
        for node in selected_nodes:
            df_node = df_day[df_day['node_id'] == node]
            if not df_node.empty:
                plt.plot(df_node['timestamp'], df_node[selected_feature], label=f'Node {node}', alpha=0.7)
        plt.title(f'{selected_feature} on {selected_date}')
        plt.xlabel("Timestamp")
        plt.ylabel(selected_feature)
        plt.legend()
        plt.grid(True)
        st.pyplot(plt.gcf())

    

    elif plot_type == "Bar":
        hourly_avg = df_day.groupby(['node_id', pd.Grouper(key='timestamp', freq='1h')])[selected_feature].mean().reset_index()

        # Create hour column for grouping
        hourly_avg['hour'] = hourly_avg['timestamp'].dt.hour
        pivot_df = hourly_avg.pivot(index='hour', columns='node_id', values=selected_feature).fillna(0)

        # Set up grouped bar chart parameters
        import numpy as np
        x = np.arange(len(pivot_df.index))  # Hour labels (0–23)
        width = 0.8 / len(selected_nodes) if len(selected_nodes) > 0 else 0.2

        plt.figure(figsize=(15, 6))
        for i, node in enumerate(selected_nodes):
            if node in pivot_df.columns:
                plt.bar(x + i * width, pivot_df[node], width=width, label=f'Node {node}')

        plt.xticks(x + width * len(selected_nodes) / 2, pivot_df.index)
        plt.xlabel("Hour of Day")
        plt.ylabel(selected_feature)
        plt.title(f'{selected_feature} Hourly Averages (Grouped Bar) on {selected_date}')
        plt.legend()
        st.pyplot(plt.gcf())


    elif plot_type == "Heatmap":
        df_hourly = df_day.groupby(['node_id', pd.Grouper(key='timestamp', freq='1h')])[selected_feature].mean().reset_index()
        pivot = df_hourly.pivot(index='timestamp', columns='node_id', values=selected_feature).fillna(0)
        plt.figure(figsize=(12, 6))
        sns.heatmap(pivot.T, cmap="viridis", cbar_kws={'label': selected_feature})
        plt.title(f'{selected_feature} Heatmap on {selected_date}')
        st.pyplot(plt.gcf())

    elif plot_type == "Trend over days":
        st.info("Displaying trends for a single node over multiple days")
        trend_node = st.selectbox("Select node for trend across days", selected_nodes)
        num_days = st.slider("How many days to show?", min_value=2, max_value=14, value=5)
        plt.figure(figsize=(14, 6))
        for i in range(num_days):
            date = selected_date + timedelta(days=i)
            df_day = sensor_df[(sensor_df['timestamp'].dt.date == date) & (sensor_df['node_id'] == trend_node)]
            if df_day.empty:
                continue
            plt.plot(df_day['timestamp'], df_day[selected_feature], label=str(date))
        plt.title(f'{selected_feature} Trend for Node {trend_node} Over {num_days} Days')
        plt.xlabel('Time')
        plt.ylabel(selected_feature)
        plt.legend()
        plt.grid(True)
        st.pyplot(plt.gcf())
