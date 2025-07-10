"""
Data Cleaning for the framework; ML and Semantically based cleaning
"""

import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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


def get_date_range_for_table(conn, default_days=30):
    """Get appropriate date range for measurements table"""
    try:
        # Get data range from measurements table
        date_query = "SELECT MIN(timestamp) as min_date, MAX(timestamp) as max_date FROM measurements"
        date_df = pd.read_sql_query(date_query, conn)
        
        if not date_df.empty and date_df['min_date'].iloc[0]:
            min_date = pd.to_datetime(date_df['min_date'].iloc[0]).date()
            max_date = pd.to_datetime(date_df['max_date'].iloc[0]).date()
            
            # Default to last month of available data
            default_start = max_date - timedelta(days=default_days)
            if default_start < min_date:
                default_start = min_date
                
            return min_date, max_date, default_start, max_date
        else:
            # Fallback for empty data - use 2021-2022 range
            return datetime(2021, 1, 1).date(), datetime(2022, 12, 31).date(), datetime(2022, 12, 1).date(), datetime(2022, 12, 31).date()
    except:
        # Fallback dates for 2021-2022
        return datetime(2021, 1, 1).date(), datetime(2022, 12, 31).date(), datetime(2022, 12, 1).date(), datetime(2022, 12, 31).date()
    





def show():
    st.header("🧹 Data cleaning")
    st.markdown("Filtering Outliers, irregularities, null values, and duplicate records")
    
    db_path = os.getenv('DATABASE_PATH', 'sensor_data.db')
    
    if not os.path.exists(db_path):
        st.error("Database file not found. Please check your .env configuration.")
        return
    
    try:
        conn = sqlite3.connect(db_path)
        
        # Get available tables
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        available_tables = [table[0] for table in cursor.fetchall()]
        
        if not available_tables:
            st.warning("No tables found in the database.")
            conn.close()
            return
        
        # Table selection
        st.subheader("🎯 Table Selection")
        table_options = [t for t in TABLES_SCHEMA.keys() if t in available_tables]
        
        if not table_options:
            st.error("Expected sensor tables not found in database.")
            conn.close()
            return
        
        selected_table = st.selectbox("Choose table to explore:", table_options)

        # Date filtering for all tables (via measurements join)
        st.subheader("📅 Date Filtering")
        
        min_date, max_date, default_start, default_end = get_date_range_for_table(conn)
        
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date:",
                value=default_start,
                min_value=min_date,
                max_value=max_date,
                key="db_start_date"
            )
        
        with col2:
            end_date = st.date_input(
                "End Date:",
                value=default_end,
                min_value=min_date,
                max_value=max_date,
                key="db_end_date"
            )
        
        # Validate date range
        if start_date > end_date:
            st.error("Start date must be before end date.")
            conn.close()
            return
        
        date_diff = (end_date - start_date).days
        if date_diff > 31:
            st.warning(f"⚠️ Date range is {date_diff} days. Consider a shorter range for better performance.")
        # Build query based on selected table
        if selected_table == 'measurements':
            query = f"""
            SELECT * FROM measurements 
            WHERE timestamp >= '{start_date}' 
            AND timestamp <= '{end_date} 23:59:59'
            ORDER BY timestamp DESC
            
            """
            # LIMIT 10000
        else:
            # Join with measurements table for date filtering
            schema = TABLES_SCHEMA[selected_table]
            join_col = schema['join_col']
            
            query = f"""
            SELECT s.*, m.timestamp, m.node_id
            FROM {selected_table} s
            JOIN measurements m ON s.{join_col} = m.id
            WHERE m.timestamp >= '{start_date}'
            AND m.timestamp <= '{end_date} 23:59:59'
            ORDER BY m.timestamp DESC
            
            """
            #LIMIT 10000
        
        # Execute query and display results
        st.subheader(f"📊 {selected_table.title()} Data")
        
        try:
            with st.spinner("Loading data..."):
                df = pd.read_sql_query(query, conn)
                # Get unique node IDs from the data
            

        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            
        conn.close()
        
    except Exception as e:
        st.error(f"Database connection error: {str(e)}")
        if 'conn' in locals():
            conn.close() 
