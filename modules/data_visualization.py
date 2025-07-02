"""
Data Visualization Page - Interactive charts and graphs
"""

import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta

load_dotenv()

# Known table schema for sensor data
TABLES_SCHEMA = {
    'measurements': {
        'columns': ['id', 'node_id', 'timestamp'],
        'datetime_col': 'timestamp',
        'description': 'Main measurements table with timestamps'
    },
    'sensor_bme680': {
        'columns': ['id', 'measurement_id', 'humidity', 'temperature', 'gas_resistance', 'pressure'],
        'join_col': 'measurement_id',
        'description': 'BME680 sensor data (humidity, temperature, gas, pressure)',
        'metrics': ['humidity', 'temperature', 'gas_resistance', 'pressure']
    },
    'sensor_scd30': {
        'columns': ['id', 'measurement_id', 'co2', 'temperature', 'humidity'],
        'join_col': 'measurement_id',
        'description': 'SCD30 sensor data (CO2, temperature, humidity)',
        'metrics': ['co2', 'temperature', 'humidity']
    },
    'sensor_sps30': {
        'columns': ['id', 'measurement_id', 'mass_conc_pm1', 'mass_conc_pm2_5', 'mass_conc_pm4', 'mass_conc_pm10', 'num_conc_pm0_5', 'num_conc_pm1', 'num_conc_pm2_5', 'num_conc_pm4', 'num_conc_pm10', 'particle_size'],
        'join_col': 'measurement_id',
        'description': 'SPS30 sensor data (particulate matter concentrations)',
        'metrics': ['mass_conc_pm2_5', 'mass_conc_pm10', 'particle_size']
    }
}

def get_date_range_for_sensor_data(conn, default_days=7):
    """Get appropriate date range for sensor measurements (2021-2022 data)"""
    try:
        date_query = "SELECT MIN(timestamp) as min_date, MAX(timestamp) as max_date FROM measurements"
        date_df = pd.read_sql_query(date_query, conn)
        
        if not date_df.empty and date_df['min_date'].iloc[0]:
            min_date = pd.to_datetime(date_df['min_date'].iloc[0]).date()
            max_date = pd.to_datetime(date_df['max_date'].iloc[0]).date()
            
            # Default to last week of available data
            default_start = max_date - timedelta(days=default_days)
            if default_start < min_date:
                default_start = min_date
                
            return min_date, max_date, default_start, max_date
        else:
            # Fallback for 2021-2022 sensor data range
            return datetime(2021, 1, 1).date(), datetime(2022, 12, 31).date(), datetime(2022, 12, 24).date(), datetime(2022, 12, 31).date()
    except:
        return datetime(2021, 1, 1).date(), datetime(2022, 12, 31).date(), datetime(2022, 12, 24).date(), datetime(2022, 12, 31).date()

def show():
    st.header("📊 Data Visualization")
    st.markdown("Create interactive visualizations from your sensor data.")
    
    db_path = os.getenv('DATABASE_PATH', 'sensor_data.db')
    
    if not os.path.exists(db_path):
        st.error("Database file not found. Please check your .env configuration.")
        return
    
    try:
        conn = sqlite3.connect(db_path)
        
        # Get all tables
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [table[0] for table in cursor.fetchall()]
        
        if not tables:
            st.warning("No tables found in the database.")
            conn.close()
            return
        
        # Table selection
        selected_table = st.selectbox("Select a table for visualization:", tables)
        
        if selected_table:
            # First, get table schema to identify date columns
            cursor.execute(f"PRAGMA table_info({selected_table})")
            columns_info = cursor.fetchall()
            all_columns = [col[1] for col in columns_info]
            
            # Get a small sample to identify datetime columns
            sample_df = pd.read_sql_query(f"SELECT * FROM {selected_table} LIMIT 100", conn)
            
            if sample_df.empty:
                st.warning("No data found in this table.")
                conn.close()
                return
            
            # Identify potential datetime columns
            datetime_cols = []
            for col in all_columns:
                try:
                    pd.to_datetime(sample_df[col].dropna().iloc[:10])
                    datetime_cols.append(col)
                except:
                    pass
            
            # Date filtering section
            st.subheader("📅 Date Range Selection")
            
            if not datetime_cols:
                st.warning("No datetime columns detected. Loading recent data only...")
                # Load limited data without date filtering
                df = pd.read_sql_query(f"SELECT * FROM {selected_table} LIMIT 10000", conn)
            else:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    date_column = st.selectbox("Select date column:", datetime_cols)
                
                with col2:
                    time_period = st.selectbox(
                        "Time period:",
                        ["1 Hour", "6 Hours", "1 Day", "1 Week", "1 Month"],
                        index=2  # Default to 1 Day
                    )
                
                with col3:
                    # Get min/max dates from the table
                    date_query = f"SELECT MIN({date_column}) as min_date, MAX({date_column}) as max_date FROM {selected_table}"
                    date_range_df = pd.read_sql_query(date_query, conn)
                    
                    if not date_range_df.empty and date_range_df['min_date'].iloc[0]:
                        min_date = pd.to_datetime(date_range_df['min_date'].iloc[0]).date()
                        max_date = pd.to_datetime(date_range_df['max_date'].iloc[0]).date()
                        
                        start_date = st.date_input(
                            "Start date:",
                            value=max_date - pd.Timedelta(days=1),  # Default to yesterday
                            min_value=min_date,
                            max_value=max_date
                        )
                    else:
                        start_date = st.date_input("Start date:")
                
                # Calculate end date based on time period
                start_datetime = pd.Timestamp(start_date)
                if time_period == "1 Hour":
                    end_date = start_datetime + pd.Timedelta(hours=1)
                elif time_period == "6 Hours":
                    end_date = start_datetime + pd.Timedelta(hours=6)
                elif time_period == "1 Day":
                    end_date = start_datetime + pd.Timedelta(days=1)
                elif time_period == "1 Week":
                    end_date = start_datetime + pd.Timedelta(weeks=1)
                elif time_period == "1 Month":
                    end_date = start_datetime + pd.Timedelta(days=30)
                
                # Validate date range (max 1 month)
                if (end_date - start_datetime).days > 31:
                    st.error("⚠️ Date range cannot exceed 1 month. Please select a shorter period.")
                    return
                
                st.info(f"📊 Loading data from {start_date} to {end_date.date()} ({time_period})")
                
                # Load filtered data
                query = f"""
                SELECT * FROM {selected_table} 
                WHERE {date_column} >= '{start_date}' 
                AND {date_column} < '{end_date}'
                ORDER BY {date_column}
                LIMIT 50000
                """
                
                with st.spinner("Loading filtered data..."):
                    df = pd.read_sql_query(query, conn)
                
                if df.empty:
                    st.warning(f"No data found for the selected date range ({start_date} to {end_date.date()})")
                    return
                
                st.success(f"✅ Loaded {len(df):,} records for visualization")
            
            # Get column information from loaded data
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
            
            # Update datetime columns based on actual data
            datetime_cols_actual = df.select_dtypes(include=['datetime64']).columns.tolist()
            for col in df.columns:
                if col not in datetime_cols_actual:
                    try:
                        pd.to_datetime(df[col].dropna().iloc[:10])
                        datetime_cols_actual.append(col)
                    except:
                        pass
            datetime_cols = datetime_cols_actual
            
            st.subheader("Chart Configuration")
            
            # Chart type selection
            chart_types = [
                "Line Chart", "Bar Chart", "Scatter Plot", "Histogram", 
                "Box Plot", "Heatmap", "Time Series", "3D Scatter"
            ]
            
            selected_chart = st.selectbox("Select chart type:", chart_types)
            
            # Chart-specific configurations
            if selected_chart == "Line Chart":
                create_line_chart(df, numeric_cols, categorical_cols, datetime_cols)
            
            elif selected_chart == "Bar Chart":
                create_bar_chart(df, numeric_cols, categorical_cols)
            
            elif selected_chart == "Scatter Plot":
                create_scatter_plot(df, numeric_cols, categorical_cols)
            
            elif selected_chart == "Histogram":
                create_histogram(df, numeric_cols)
            
            elif selected_chart == "Box Plot":
                create_box_plot(df, numeric_cols, categorical_cols)
            
            elif selected_chart == "Heatmap":
                create_heatmap(df, numeric_cols)
            
            elif selected_chart == "Time Series":
                create_time_series(df, numeric_cols, datetime_cols)
            
            elif selected_chart == "3D Scatter":
                create_3d_scatter(df, numeric_cols, categorical_cols)
        
        # Display sensor database overview
        with st.expander("🔬 Sensor Database Overview", expanded=False):
            st.markdown("**Available Sensor Types:**")
            for table_name, schema in TABLES_SCHEMA.items():
                if table_name in tables and table_name != 'measurements':
                    st.markdown(f"**{table_name.upper()}:** {schema['description']}")
                    metrics_display = ', '.join([f"`{m}`" for m in schema['metrics']])
                    st.markdown(f"Key metrics: {metrics_display}")
                    st.markdown("---")
        
        # Sensor selection
        st.subheader("�� Sensor Selection")
        sensor_options = [t for t in TABLES_SCHEMA.keys() if t in tables and t != 'measurements']
        
        if not sensor_options:
            st.error("No sensor tables found in database.")
            conn.close()
            return
        
        selected_sensor = st.selectbox("Choose sensor for visualization:", sensor_options)
        
        # Date filtering with 2021-2022 awareness
        st.subheader("📅 Date Filtering")
        
        min_date, max_date, default_start, default_end = get_date_range_for_sensor_data(conn)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            start_date = st.date_input(
                "Start Date:",
                value=default_start,
                min_value=min_date,
                max_value=max_date,
                key="viz_start_date"
            )
        
        with col2:
            end_date = st.date_input(
                "End Date:",
                value=default_end,
                min_value=min_date,
                max_value=max_date,
                key="viz_end_date"
            )
        
        with col3:
            time_period = st.selectbox(
                "Quick Select:",
                ["Custom", "Last 7 Days", "Last Month", "Dec 2022", "All 2022", "All 2021"],
                key="viz_period"
            )
        
        # Handle quick select periods
        if time_period != "Custom":
            if time_period == "Last 7 Days":
                start_date = max_date - timedelta(days=7)
                end_date = max_date
            elif time_period == "Last Month":
                start_date = max_date - timedelta(days=30)
                end_date = max_date
            elif time_period == "Dec 2022":
                start_date = datetime(2022, 12, 1).date()
                end_date = datetime(2022, 12, 31).date()
            elif time_period == "All 2022":
                start_date = datetime(2022, 1, 1).date()
                end_date = datetime(2022, 12, 31).date()
            elif time_period == "All 2021":
                start_date = datetime(2021, 1, 1).date()
                end_date = datetime(2021, 12, 31).date()
        
        # Validate date range
        if start_date > end_date:
            st.error("Start date must be before end date.")
            conn.close()
            return
        
        date_diff = (end_date - start_date).days
        if date_diff > 31:
            st.warning(f"⚠️ Date range is {date_diff} days. Large ranges may affect performance.")
        
        # Build sensor data query with join to measurements
        schema = TABLES_SCHEMA[selected_sensor]
        join_col = schema['join_col']
        
        query = f"""
        SELECT s.*, m.timestamp, m.node_id
        FROM {selected_sensor} s
        JOIN measurements m ON s.{join_col} = m.id
        WHERE m.timestamp >= '{start_date}'
        AND m.timestamp <= '{end_date} 23:59:59'
        ORDER BY m.timestamp DESC
        LIMIT 50000
        """
        
        with st.spinner("Loading sensor data..."):
            sensor_df = pd.read_sql_query(query, conn)
        
        if sensor_df.empty:
            st.warning("No data found for the selected sensor and date range.")
            conn.close()
            return
        
        st.success("✅ Loaded sensor data")
        
        # Get column information from sensor data
        numeric_cols = sensor_df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = sensor_df.select_dtypes(include=['object']).columns.tolist()
        
        # Update datetime columns based on actual data
        datetime_cols_actual = sensor_df.select_dtypes(include=['datetime64']).columns.tolist()
        for col in sensor_df.columns:
            if col not in datetime_cols_actual:
                try:
                    pd.to_datetime(sensor_df[col].dropna().iloc[:10])
                    datetime_cols_actual.append(col)
                except:
                    pass
        datetime_cols = datetime_cols_actual
        
        st.subheader("Sensor Data")
        st.write(sensor_df.head())
        
        st.subheader("Chart Configuration")
        
        # Chart type selection
        chart_types = [
            "Line Chart", "Bar Chart", "Scatter Plot", "Histogram", 
            "Box Plot", "Heatmap", "Time Series", "3D Scatter"
        ]
        
        selected_chart = st.selectbox("Select chart type:", chart_types)
        
        # Chart-specific configurations
        if selected_chart == "Line Chart":
            create_line_chart(sensor_df, numeric_cols, categorical_cols, datetime_cols)
        
        elif selected_chart == "Bar Chart":
            create_bar_chart(sensor_df, numeric_cols, categorical_cols)
        
        elif selected_chart == "Scatter Plot":
            create_scatter_plot(sensor_df, numeric_cols, categorical_cols)
        
        elif selected_chart == "Histogram":
            create_histogram(sensor_df, numeric_cols)
        
        elif selected_chart == "Box Plot":
            create_box_plot(sensor_df, numeric_cols, categorical_cols)
        
        elif selected_chart == "Heatmap":
            create_heatmap(sensor_df, numeric_cols)
        
        elif selected_chart == "Time Series":
            create_time_series(sensor_df, numeric_cols, datetime_cols)
        
        elif selected_chart == "3D Scatter":
            create_3d_scatter(sensor_df, numeric_cols, categorical_cols)
        
        conn.close()
        
    except Exception as e:
        st.error(f"Error creating visualization: {str(e)}")
        if 'conn' in locals():
            conn.close()

def create_line_chart(df, numeric_cols, categorical_cols, datetime_cols):
    col1, col2 = st.columns(2)
    
    with col1:
        x_col = st.selectbox("X-axis:", datetime_cols + numeric_cols + categorical_cols, key="line_x")
        y_col = st.selectbox("Y-axis:", numeric_cols, key="line_y")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + categorical_cols, key="line_color")
        line_group = st.selectbox("Group by (optional):", [None] + categorical_cols, key="line_group")
    
    if x_col and y_col:
        fig = px.line(df, x=x_col, y=y_col, color=color_col, line_group=line_group,
                      title=f"{y_col} vs {x_col}")
        st.plotly_chart(fig, use_container_width=True)

def create_bar_chart(df, numeric_cols, categorical_cols):
    col1, col2 = st.columns(2)
    
    with col1:
        x_col = st.selectbox("X-axis:", categorical_cols + numeric_cols, key="bar_x")
        y_col = st.selectbox("Y-axis:", numeric_cols, key="bar_y")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + categorical_cols, key="bar_color")
        orientation = st.selectbox("Orientation:", ["vertical", "horizontal"], key="bar_orient")
    
    if x_col and y_col:
        fig = px.bar(df, x=x_col, y=y_col, color=color_col,
                     title=f"{y_col} by {x_col}",
                     orientation='h' if orientation == "horizontal" else 'v')
        st.plotly_chart(fig, use_container_width=True)

def create_scatter_plot(df, numeric_cols, categorical_cols):
    col1, col2 = st.columns(2)
    
    with col1:
        x_col = st.selectbox("X-axis:", numeric_cols, key="scatter_x")
        y_col = st.selectbox("Y-axis:", numeric_cols, key="scatter_y")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + categorical_cols + numeric_cols, key="scatter_color")
        size_col = st.selectbox("Size by (optional):", [None] + numeric_cols, key="scatter_size")
    
    if x_col and y_col:
        fig = px.scatter(df, x=x_col, y=y_col, color=color_col, size=size_col,
                         title=f"{y_col} vs {x_col}")
        st.plotly_chart(fig, use_container_width=True)

def create_histogram(df, numeric_cols):
    col1, col2 = st.columns(2)
    
    with col1:
        x_col = st.selectbox("Column:", numeric_cols, key="hist_x")
        bins = st.slider("Number of bins:", 10, 100, 30, key="hist_bins")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + df.select_dtypes(include=['object']).columns.tolist(), key="hist_color")
    
    if x_col:
        fig = px.histogram(df, x=x_col, color=color_col, nbins=bins,
                          title=f"Distribution of {x_col}")
        st.plotly_chart(fig, use_container_width=True)

def create_box_plot(df, numeric_cols, categorical_cols):
    col1, col2 = st.columns(2)
    
    with col1:
        y_col = st.selectbox("Y-axis (numeric):", numeric_cols, key="box_y")
        x_col = st.selectbox("X-axis (categorical, optional):", [None] + categorical_cols, key="box_x")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + categorical_cols, key="box_color")
    
    if y_col:
        fig = px.box(df, x=x_col, y=y_col, color=color_col,
                     title=f"Box Plot of {y_col}" + (f" by {x_col}" if x_col else ""))
        st.plotly_chart(fig, use_container_width=True)

def create_heatmap(df, numeric_cols):
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for a heatmap.")
        return
    
    correlation_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(correlation_matrix, 
                    title="Correlation Heatmap",
                    color_continuous_scale="RdBu",
                    aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

def create_time_series(df, numeric_cols, datetime_cols):
    if not datetime_cols:
        st.warning("No datetime columns found for time series.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        time_col = st.selectbox("Time column:", datetime_cols, key="ts_time")
        y_col = st.selectbox("Y-axis:", numeric_cols, key="ts_y")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + df.select_dtypes(include=['object']).columns.tolist(), key="ts_color")
    
    if time_col and y_col:
        # Convert to datetime if needed
        df_plot = df.copy()
        df_plot[time_col] = pd.to_datetime(df_plot[time_col])
        
        fig = px.line(df_plot, x=time_col, y=y_col, color=color_col,
                      title=f"{y_col} over Time")
        st.plotly_chart(fig, use_container_width=True)

def create_3d_scatter(df, numeric_cols, categorical_cols):
    if len(numeric_cols) < 3:
        st.warning("Need at least 3 numeric columns for a 3D scatter plot.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_col = st.selectbox("X-axis:", numeric_cols, key="3d_x")
        y_col = st.selectbox("Y-axis:", numeric_cols, key="3d_y")
        z_col = st.selectbox("Z-axis:", numeric_cols, key="3d_z")
    
    with col2:
        color_col = st.selectbox("Color by (optional):", [None] + categorical_cols + numeric_cols, key="3d_color")
        size_col = st.selectbox("Size by (optional):", [None] + numeric_cols, key="3d_size")
    
    if x_col and y_col and z_col:
        fig = px.scatter_3d(df, x=x_col, y=y_col, z=z_col, color=color_col, size=size_col,
                           title=f"3D Scatter: {x_col}, {y_col}, {z_col}")
        st.plotly_chart(fig, use_container_width=True) 