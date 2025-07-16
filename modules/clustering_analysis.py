import streamlit as st

def show(sensor_df):
    st.subheader("📈 Clustering Analysis")
    #st.info("This is a placeholder. Feature trend plots will be shown here.")

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from collections import defaultdict, Counter
from itertools import combinations
from datetime import timedelta

def show(merged_df):
    st.title("🔗 Clustering Analysis")

    st.markdown("""
    Analyze how sensor nodes group together based on behavior for a given feature over one or multiple days.
    Includes cluster assignment visualization, co-clustering matrix, and consistency tracking.
    """)

    # Reset cluster log to avoid duplication on reruns
    if st.button("Reset Cluster Log"):
        st.session_state.cluster_log = defaultdict(list)

    if 'cluster_log' not in st.session_state:
        st.session_state.cluster_log = defaultdict(list)

    with st.expander("🔧 Configuration", expanded=True):
        feature = st.selectbox("Select Feature", merged_df.columns.drop(['timestamp', 'node_id']))
        date_range = st.date_input("Select Date(s)", [])
        cluster_mode = st.radio("Mode", ["Daily Clustering", "Cluster Consistency Matrix", "Co-Cluster Frequency"], horizontal=True)
        n_clusters = st.slider("Number of Clusters", 2, 10, 3)

    def cluster_nodes_by_feature_day_heatmap(df, feature, date, n_clusters):
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df_day = df[df['timestamp'].dt.date == date]
        if df_day.empty or feature not in df_day.columns:
            st.warning(f"No data for {feature} on {date}")
            return

        df_hourly = df_day.groupby(['node_id', pd.Grouper(key='timestamp', freq='1h')])[feature].mean().reset_index()
        df_pivot = df_hourly.pivot(index='timestamp', columns='node_id', values=feature).ffill().bfill().dropna(how='all')
        X = df_pivot.T.dropna(axis=0)

        if X.shape[0] < n_clusters:
            st.warning(f"Not enough nodes for {n_clusters} clusters on {date}")
            return

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        X['cluster'] = kmeans.fit_predict(X)

        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(X.drop(columns='cluster'), cmap='coolwarm', ax=ax)
        ax.set_title(f"{feature} Patterns by Node on {date} (Clustered)")
        st.pyplot(fig)

        cluster_df = X['cluster'].sort_values().reset_index().rename(columns={'index': 'node_id'})
        st.write("### Cluster Assignments", cluster_df)

        # Avoid duplicates
        existing = {(d, f): set(v) for (d, f), v in st.session_state.cluster_log.items()}
        for node, cluster_id in cluster_df.values:
            if (node, cluster_id) not in existing.get((date, feature), set()):
                st.session_state.cluster_log[(date, feature)].append((node, int(cluster_id)))

    def track_consistent_clusters(df, feature, start_date, num_days, n_clusters):
        cluster_history = defaultdict(list)
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        for i in range(num_days):
            date = start_date + timedelta(days=i)
            df_day = df[df['timestamp'].dt.date == date]
            if df_day.empty:
                continue

            df_hourly = df_day.groupby(['node_id', pd.Grouper(key='timestamp', freq='1h')])[feature].mean().reset_index()
            df_pivot = df_hourly.pivot(index='timestamp', columns='node_id', values=feature).ffill().bfill().dropna(how='all')
            X = df_pivot.T.dropna(axis=0)

            if X.shape[0] < n_clusters:
                continue

            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            X['cluster'] = kmeans.fit_predict(X)

            for node_id, cluster_id in X['cluster'].items():
                cluster_history[node_id].append(cluster_id)

        if not cluster_history:
            st.warning("No clustering data collected")
            return

        nodes = list(cluster_history.keys())
        similarity_matrix = pd.DataFrame(index=nodes, columns=nodes, dtype=float)

        for n1 in nodes:
            for n2 in nodes:
                matches = sum(np.array(cluster_history[n1]) == np.array(cluster_history[n2]))
                total = min(len(cluster_history[n1]), len(cluster_history[n2]))
                similarity_matrix.loc[n1, n2] = matches / total if total > 0 else 0

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(similarity_matrix, cmap='YlGnBu', annot=True, fmt=".2f", ax=ax)
        ax.set_title(f"Cluster Co-Occurrence Over {num_days} Days ({feature})")
        st.pyplot(fig)

    def co_clustering_frequency():
        cluster_log = st.session_state.cluster_log
        if not cluster_log:
            st.warning("No cluster log found. Run clustering first.")
            return

        co_cluster_counts = Counter()
        total_counts = Counter()

        for (_, _), cluster_entries in cluster_log.items():
            label_groups = defaultdict(list)
            for node, label in cluster_entries:
                label_groups[label].append(node)

            for group in label_groups.values():
                for node1, node2 in combinations(sorted(group), 2):
                    co_cluster_counts[(node1, node2)] += 1
                    co_cluster_counts[(node2, node1)] += 1
                for node in group:
                    total_counts[node] += 1

        nodes = sorted(set(n for pair in co_cluster_counts for n in pair))
        matrix = pd.DataFrame(index=nodes, columns=nodes, data=0.0)

        for (n1, n2), count in co_cluster_counts.items():
            matrix.loc[n1, n2] = count

        for n in nodes:
            matrix.loc[n, n] = total_counts[n]

        norm_matrix = matrix.copy()
        for i in nodes:
            for j in nodes:
                if i != j:
                    denom = min(total_counts[i], total_counts[j])
                    norm_matrix.loc[i, j] = matrix.loc[i, j] / denom if denom > 0 else 0

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(norm_matrix, cmap="Blues", annot=True, fmt=".2f", ax=ax)
        ax.set_title("Co-clustering Frequency (Normalized)")
        st.pyplot(fig)

    if cluster_mode == "Daily Clustering":
        for selected_date in date_range:
            cluster_nodes_by_feature_day_heatmap(merged_df, feature, selected_date, n_clusters)

    elif cluster_mode == "Cluster Consistency Matrix":
        if len(date_range) < 2:
            st.warning("Please select at least 2 days for tracking cluster consistency.")
        else:
            track_consistent_clusters(merged_df, feature, date_range[0], len(date_range), n_clusters)

    elif cluster_mode == "Co-Cluster Frequency":
        co_clustering_frequency()
