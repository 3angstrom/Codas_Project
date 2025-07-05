"""
Task Analysis Page - Sensor Data Clustering and Pattern Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
import os
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.stats import zscore
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Define tab10 colors to match matplotlib's tab10 colormap
TAB10_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
]

def show():
    st.header("🔍 Task Analysis")
    st.markdown("Analyze and cluster sensor data for any specified time period with advanced filtering options.")
    
    # Main page controls
    st.subheader("⚙️ Analysis Parameters.")
    
    # Create columns for better layout
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**📅 Time Period**")
        start_date = st.date_input(
            "Start Date",
            value=datetime(2022, 7, 1),
            help="Select the starting date for analysis"
        )
        
        num_days = st.number_input(
            "Number of Days",
            min_value=1,
            max_value=365,
            value=7,
            help="Number of days to analyze from the start date"
        )
    
    with col2:
        st.markdown("**🔬 Clustering Settings**")
        clusters = st.slider(
            "Number of Clusters",
            min_value=2,
            max_value=20,
            value=10,
            help="Number of clusters to create"
        )
    
    with col3:
        st.markdown("**🔧 Filtering Options**")
        working_hours_only = st.checkbox(
            "Working Hours Only (9 AM - 5 PM)",
            value=False,
            help="Only analyze data during working hours"
        )
        
        exclude_weekends = st.checkbox(
            "Exclude Weekends",
            value=False,
            help="Exclude Saturday and Sunday data"
        )
    
    # Analysis button (centered)
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🚀 Run Analysis", type="primary", use_container_width=True):
            st.session_state.run_analysis = True
            st.session_state.analysis_params = {
                'start_date': start_date.strftime('%Y-%m-%d'),
                'num_days': num_days,
                'clusters': clusters,
                'working_hours_only': working_hours_only,
                'exclude_weekends': exclude_weekends
            }
    
    st.divider()
    
    # Display current parameters
    st.subheader("📊 Current Analysis Parameters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Start Date", start_date.strftime('%Y-%m-%d'))
        st.metric("Number of Days", num_days)
    
    with col2:
        st.metric("Number of Clusters", clusters)
        end_date = start_date + timedelta(days=num_days-1)
        st.metric("End Date", end_date.strftime('%Y-%m-%d'))
    
    with col3:
        st.metric("Working Hours Only", "Yes" if working_hours_only else "No")
        st.metric("Exclude Weekends", "Yes" if exclude_weekends else "No")
    
    # Run analysis if button was clicked
    if st.session_state.get('run_analysis', False):
        with st.spinner("Running cluster analysis..."):
            try:
                params = st.session_state.analysis_params
                results = get_clusters_for_period(
                    start_date=params['start_date'],
                    num_days=params['num_days'],
                    clusters=params['clusters'],
                    working_hours_only=params['working_hours_only'],
                    exclude_weekends=params['exclude_weekends']
                )
                
                if results[0] is not None:
                    df_pca, df_scaled, df_temporal, kmeans, pca = results
                    
                    # Store results in session state
                    st.session_state.analysis_results = {
                        'df_pca': df_pca,
                        'df_scaled': df_scaled,
                        'df_temporal': df_temporal,
                        'kmeans': kmeans,
                        'pca': pca,
                        'params': params
                    }
                    
                    st.success("✅ Analysis completed successfully!")
                    
                    # Display results
                    display_analysis_results(df_pca, df_scaled, df_temporal, kmeans, pca, params)
                else:
                    st.error("❌ No data found for the specified parameters. Please adjust your selection.")
                    
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.exception(e)
        
        # Reset the analysis trigger
        st.session_state.run_analysis = False
    
    # Display previous results if available
    elif 'analysis_results' in st.session_state:
        st.info("📋 Showing previous analysis results. Use the sidebar to run a new analysis.")
        results = st.session_state.analysis_results
        display_analysis_results(
            results['df_pca'], 
            results['df_scaled'], 
            results['df_temporal'], 
            results['kmeans'], 
            results['pca'], 
            results['params']
        )
    else:
        st.info("👆 Use the sidebar controls to configure your analysis parameters and click 'Run Analysis' to begin.")

def get_clusters_for_period(start_date, num_days=7, clusters=10, working_hours_only=False, exclude_weekends=False):
    """
    Analyze and cluster sensor data for any specified number of days starting from the given date.
    """
    
    # Calculate end date
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = start_dt + timedelta(days=num_days-1)
    end_date = end_dt.strftime('%Y-%m-%d')
    
    st.write(f"📅 Analyzing data for {num_days} days: {start_date} to {end_date}")
    st.write(f"🗓️ Start day: {start_dt.strftime('%A')}, End day: {end_dt.strftime('%A')}")
    
    # Build query conditions
    conditions = []
    
    # Date range condition
    conditions.append(f"strftime('%Y-%m-%d', m.timestamp) BETWEEN '{start_date}' AND '{end_date}'")
    
    # Working hours condition
    if working_hours_only:
        st.info("🕘 Only working hours (9 AM - 5 PM) are considered.")
        conditions.append("strftime('%H', m.timestamp) BETWEEN '09' AND '17'")
    
    # Weekend exclusion condition
    if exclude_weekends:
        st.info("📅 Weekends (Saturday and Sunday) are excluded.")
        conditions.append("strftime('%w', m.timestamp) NOT IN ('0', '6')")
    
    # Combine all conditions
    where_clause = " AND ".join(conditions)
    
    # Features to extract
    features_to_use = [
        "bme.gas_resistance",
        "bme.pressure", 
        "bme.temperature AS bme_temp",
        "bme.humidity AS bme_hum",
        "scd.co2",
        "sps.mass_conc_pm1",
        "sps.mass_conc_pm2_5",
        "sps.mass_conc_pm4", 
        "sps.mass_conc_pm10",
        "sps.num_conc_pm0_5",
        "sps.num_conc_pm1",
        "sps.num_conc_pm2_5",
        "sps.num_conc_pm4",
        "sps.num_conc_pm10",
        "sps.particle_size"
    ]
    features_joined = ", ".join(features_to_use)
    
    # Query for the specified period
    query = f"""
    SELECT m.timestamp,
        {features_joined}
    FROM measurements m
    LEFT JOIN sensor_bme680 bme ON m.id = bme.measurement_id
    LEFT JOIN sensor_scd30 scd ON m.id = scd.measurement_id
    LEFT JOIN sensor_sps30 sps ON m.id = sps.measurement_id
    WHERE {where_clause};
    """
    
    st.write(f"🔍 Query conditions: {where_clause}")
    
    # Connect to database
    db_path = os.getenv('DATABASE_PATH', 'sensor_data.db')
    conn = sqlite3.connect(db_path)
    
    try:
        df = pd.read_sql(query, conn)
        
        if df.empty:
            st.warning("⚠️ No data found for the specified period and conditions!")
            return None, None, None, None, None
        
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        
        # Remove missing values
        df_analysis = df.copy()
        df_analysis = df_analysis.dropna()
        
        st.write(f"📊 Available features: {list(df_analysis.columns)}")
        st.write(f"📈 Data shape: {df_analysis.shape}")
        
        if df_analysis.empty:
            st.warning("⚠️ No valid data remaining after removing missing values!")
            return None, None, None, None, None
        
        # Preprocessing and outlier removal
        features = df_analysis.columns
        scaler = StandardScaler()
        df_scaled = pd.DataFrame(scaler.fit_transform(df_analysis), 
                               columns=features, index=df_analysis.index)
        
        # Remove outliers using z-score
        z_scores = df_scaled.apply(zscore)
        df_no_outliers = df_scaled[(z_scores.abs() < 3).all(axis=1)]
        
        st.write(f"🔧 Original shape: {df_scaled.shape}, After outlier removal: {df_no_outliers.shape}")
        df_scaled = df_no_outliers
        
        if df_scaled.empty:
            st.warning("⚠️ No data remaining after outlier removal!")
            return None, None, None, None, None
        
        # Add temporal features for better clustering
        df_temporal = df_scaled.copy()
        
        # Extract temporal features safely
        timestamps = pd.Series(df_temporal.index, index=df_temporal.index)
        df_temporal['hour'] = timestamps.dt.hour
        df_temporal['day_of_week'] = timestamps.dt.dayofweek
        df_temporal['is_weekend'] = df_temporal['day_of_week'].isin([5, 6]).astype(int)
        start_date_obj = timestamps.min()
        df_temporal['day_of_period'] = (timestamps - start_date_obj).dt.days
        
        # Normalize temporal features
        temporal_scaler = StandardScaler()
        temporal_features = ['hour', 'day_of_week', 'is_weekend', 'day_of_period']
        df_temporal[temporal_features] = temporal_scaler.fit_transform(df_temporal[temporal_features])
        
        # PCA for dimensionality reduction
        n_components = min(3, len(df_scaled.columns))
        pca = PCA(n_components=n_components)
        sensor_features = [col for col in df_scaled.columns if col in features]
        df_pca = pd.DataFrame(pca.fit_transform(df_scaled[sensor_features]), 
                             columns=[f"PC{i+1}" for i in range(n_components)], 
                             index=df_scaled.index)
        
        st.write(f"🔬 PCA explained variance ratio: {pca.explained_variance_ratio_}")
        st.write(f"📊 Total variance explained: {sum(pca.explained_variance_ratio_):.3f}")
        
        # Clustering using both sensor data and temporal features
        clustering_features = df_temporal
        kmeans = KMeans(n_clusters=clusters, random_state=42, n_init=10)
        df_pca["cluster"] = kmeans.fit_predict(clustering_features).astype(str)
        
        return df_pca, df_scaled, df_temporal, kmeans, pca
        
    finally:
        conn.close()

def display_analysis_results(df_pca, df_scaled, df_temporal, kmeans, pca, params):
    """Display the analysis results using Streamlit components."""
    
    st.subheader("📊 Analysis Results")
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📈 PCA Visualizations", "⏱️ Timeline Analysis", "📊 Pattern Analysis", "📋 Summary"])
    
    with tab1:
        create_pca_visualizations(df_pca, pca, params)
    
    with tab2:
        create_timeline_visualizations(df_pca, params)
    
    with tab3:
        create_pattern_analysis(df_pca, df_temporal, params)
    
    with tab4:
        create_summary_analysis(df_pca, df_temporal, params)

def create_pca_visualizations(df_pca, pca, params):
    """Create PCA scatter plots using Plotly."""
    
    st.subheader("🔬 Principal Component Analysis")
    
    n_components = len([col for col in df_pca.columns if col.startswith('PC')])
    
    if n_components >= 2:
        col1, col2 = st.columns(2)
        
        with col1:
            # PC1 vs PC2
            fig = px.scatter(
                df_pca, 
                x="PC1", 
                y="PC2", 
                color="cluster",
                title="Sensor States (PC1 vs PC2)",
                color_discrete_sequence=TAB10_COLORS,
                hover_data={'cluster': True}
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if n_components >= 3:
                # PC1 vs PC3
                fig = px.scatter(
                    df_pca, 
                    x="PC1", 
                    y="PC3", 
                    color="cluster",
                    title="Sensor States (PC1 vs PC3)",
                    color_discrete_sequence=TAB10_COLORS,
                    hover_data={'cluster': True}
                )
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)
        
        if n_components >= 3:
            # PC2 vs PC3
            fig = px.scatter(
                df_pca, 
                x="PC2", 
                y="PC3", 
                color="cluster",
                title="Sensor States (PC2 vs PC3)",
                color_discrete_sequence=TAB10_COLORS,
                hover_data={'cluster': True}
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
    
    # PCA explained variance
    st.subheader("📊 PCA Explained Variance")
    col1, col2 = st.columns(2)
    
    with col1:
        # Explained variance ratio
        explained_var = pca.explained_variance_ratio_
        fig = px.bar(
            x=[f"PC{i+1}" for i in range(len(explained_var))],
            y=explained_var,
            title="Explained Variance Ratio by Component",
            labels={'x': 'Principal Component', 'y': 'Explained Variance Ratio'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Cumulative explained variance
        cumulative_var = np.cumsum(explained_var)
        fig = px.line(
            x=[f"PC{i+1}" for i in range(len(cumulative_var))],
            y=cumulative_var,
            title="Cumulative Explained Variance",
            labels={'x': 'Principal Component', 'y': 'Cumulative Explained Variance'}
        )
        fig.add_hline(y=0.95, line_dash="dash", line_color="red", 
                     annotation_text="95% Threshold")
        st.plotly_chart(fig, use_container_width=True)

def create_timeline_visualizations(df_pca, params):
    """Create timeline visualizations."""
    
    st.subheader("⏱️ Timeline Analysis")
    
    # Cluster timeline
    fig = px.scatter(
        df_pca.reset_index(), 
        x="timestamp", 
        y="cluster",
        color="cluster",
        title=f"Process States Over {params['num_days']} Days ({params['start_date']} to {(datetime.strptime(params['start_date'], '%Y-%m-%d') + timedelta(days=params['num_days']-1)).strftime('%Y-%m-%d')})",
        color_discrete_sequence=TAB10_COLORS,
        hover_data={'cluster': True}
    )
    fig.update_layout(height=400, xaxis_title="Time", yaxis_title="Cluster ID")
    st.plotly_chart(fig, use_container_width=True)
    
    # Daily cluster distribution
    df_daily = df_pca.copy()
    df_daily['date'] = df_daily.index.date
    daily_clusters = df_daily.groupby(['date', 'cluster']).size().reset_index(name='count')
    
    fig = px.bar(
        daily_clusters,
        x='date',
        y='count',
        color='cluster',
        title="Cluster Distribution by Day",
        color_discrete_sequence=TAB10_COLORS
    )
    fig.update_layout(height=400, xaxis_title="Date", yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)

def create_pattern_analysis(df_pca, df_temporal, params):
    """Create pattern analysis visualizations."""
    
    st.subheader("📊 Pattern Analysis")
    
    # Prepare data for analysis
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    df_analysis = df_pca.copy()
    timestamps = pd.to_datetime(df_analysis.index)
    df_analysis['day_of_week'] = timestamps.dayofweek
    df_analysis['day_name'] = df_analysis['day_of_week'].map(lambda x: day_names[x])
    df_analysis['hour'] = timestamps.hour
    df_analysis['date'] = timestamps.date
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Daily cluster distribution
        daily_dist = pd.crosstab(df_analysis['day_name'], df_analysis['cluster'])
        daily_dist_norm = daily_dist.div(daily_dist.sum(axis=1), axis=0)
        
        fig = px.bar(
            daily_dist_norm,
            title='Normalized Cluster Distribution by Day of Week',
            labels={'value': 'Proportion', 'index': 'Day of Week'},
            color_discrete_sequence=TAB10_COLORS
        )
        fig.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Hourly cluster distribution
        hourly_dist = pd.crosstab(df_analysis['hour'], df_analysis['cluster'])
        hourly_dist_norm = hourly_dist.div(hourly_dist.sum(axis=1), axis=0)
        
        fig = px.line(
            hourly_dist_norm,
            title='Cluster Probability by Hour',
            labels={'value': 'Probability', 'index': 'Hour of Day'},
            color_discrete_sequence=TAB10_COLORS
        )
        fig.update_layout(height=400, xaxis_title="Hour of Day", yaxis_title="Probability")
        st.plotly_chart(fig, use_container_width=True)
    
    # Weekend vs Weekday comparison (only if weekends are included)
    if not params['exclude_weekends']:
        df_analysis['is_weekend'] = df_analysis['day_of_week'].isin([5, 6])
        weekend_dist = pd.crosstab(df_analysis['is_weekend'], df_analysis['cluster'])
        
        if len(weekend_dist.index) > 1:
            weekend_dist.index = ['Weekday', 'Weekend']
            weekend_dist_norm = weekend_dist.div(weekend_dist.sum(axis=1), axis=0)
            
            fig = px.bar(
                weekend_dist_norm,
                title='Cluster Distribution: Weekday vs Weekend',
                labels={'value': 'Proportion', 'index': 'Day Type'},
                color_discrete_sequence=TAB10_COLORS
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            day_type = 'Weekend Only' if weekend_dist.index[0] else 'Weekday Only'
            st.info(f"ℹ️ Analysis period contains {day_type} - no weekend vs weekday comparison available")

def create_summary_analysis(df_pca, df_temporal, params):
    """Create summary analysis."""
    
    st.subheader("📋 Analysis Summary")
    
    # Prepare data for analysis
    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    df_analysis = df_pca.copy()
    timestamps = pd.to_datetime(df_analysis.index)
    df_analysis['day_of_week'] = timestamps.dayofweek
    df_analysis['day_name'] = df_analysis['day_of_week'].map(lambda x: day_names[x])
    df_analysis['hour'] = timestamps.hour
    df_analysis['date'] = timestamps.date
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Data Points", len(df_analysis))
    
    with col2:
        st.metric("Unique Clusters", df_analysis['cluster'].nunique())
    
    with col3:
        st.metric("Days Analyzed", df_analysis['date'].nunique())
    
    with col4:
        date_range = f"{df_analysis.index.min().strftime('%Y-%m-%d')} to {df_analysis.index.max().strftime('%Y-%m-%d')}"
        st.metric("Date Range", date_range)
    
    # Detailed statistics
    st.subheader("📊 Detailed Statistics")
    
    # Weekend vs Weekday breakdown
    if not params['exclude_weekends']:
        df_analysis['is_weekend'] = df_analysis['day_of_week'].isin([5, 6])
        weekday_count = sum(~df_analysis['is_weekend'])
        weekend_count = sum(df_analysis['is_weekend'])
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Weekday Data Points", weekday_count)
        with col2:
            st.metric("Weekend Data Points", weekend_count)
    
    # Cluster distribution by day of week
    st.subheader("📅 Cluster Distribution by Day of Week")
    daily_summary = pd.crosstab(df_analysis['day_name'], df_analysis['cluster'])
    st.dataframe(daily_summary, use_container_width=True)
    
    # Weekend vs Weekday cluster distribution
    if not params['exclude_weekends']:
        weekend_count = sum(df_analysis['is_weekend'])
        if weekend_count > 0:
            st.subheader("🗓️ Weekend vs Weekday Cluster Distribution")
            weekend_summary = pd.crosstab(df_analysis['is_weekend'], df_analysis['cluster'])
            if len(weekend_summary.index) > 1:
                weekend_summary.index = ['Weekday', 'Weekend']
            else:
                day_type = 'Weekend' if weekend_summary.index[0] else 'Weekday'
                weekend_summary.index = [day_type]
            st.dataframe(weekend_summary, use_container_width=True)
    
    # Analysis parameters summary
    st.subheader("⚙️ Analysis Parameters")
    params_df = pd.DataFrame([
        {"Parameter": "Start Date", "Value": params['start_date']},
        {"Parameter": "Number of Days", "Value": params['num_days']},
        {"Parameter": "Number of Clusters", "Value": params['clusters']},
        {"Parameter": "Working Hours Only", "Value": "Yes" if params['working_hours_only'] else "No"},
        {"Parameter": "Exclude Weekends", "Value": "Yes" if params['exclude_weekends'] else "No"}
    ])
    st.dataframe(params_df, use_container_width=True, hide_index=True) 