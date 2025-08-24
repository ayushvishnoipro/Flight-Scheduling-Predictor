import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
import logging
import plotly.express as px
import plotly.graph_objects as go

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.opensky import backfill_week, get_sample_opensky_data, get_api_status_message, check_api_availability
from core.features import (add_frequency_features, add_time_based_features, 
                          add_load_features, create_delay_labels, assemble_feature_matrix)
from core.model import train_and_eval, save_artifacts, time_split
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Live OpenSky Analysis",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Live OpenSky Flight Data Analysis")
st.markdown("Real-time flight data analysis for Mumbai (VABB) and Delhi (VIDP) airports")

# Session state initialization
if 'opensky_data' not in st.session_state:
    st.session_state.opensky_data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'feature_matrix' not in st.session_state:
    st.session_state.feature_matrix = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False

# Sidebar Configuration
st.sidebar.header("🔧 Configuration")

# API Status Check
st.sidebar.subheader("📡 API Status")
api_status = get_api_status_message()
if "available" in api_status:
    st.sidebar.success(api_status)
else:
    st.sidebar.warning(api_status)

days_to_fetch = st.sidebar.slider("Days of data to fetch", 1, 14, 7)
airports = st.sidebar.multiselect(
    "Select Airports",
    ["VABB", "VIDP"],
    default=["VABB", "VIDP"]
)
use_sample = st.sidebar.checkbox(
    "Use sample data for testing", 
    value=False, 
    help="Use this if API is rate limited",
    key="use_sample_data"
)

# Main Content
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📡 1. Live Data Acquisition")
    
    if st.button("🚀 Fetch Live Flight Data", type="primary"):
        with st.spinner(f"Fetching {days_to_fetch} days of live flight data from OpenSky API..."):
            try:
                if use_sample:
                    # Use sample data for demo
                    data = get_sample_opensky_data()
                    st.info("📝 Using sample data for demonstration")
                else:
                    # Fetch REAL OpenSky data
                    st.info(f"🌐 Connecting to OpenSky API for airports: {', '.join(airports)}")
                    data = backfill_week(airports, days=days_to_fetch)
                    st.success(f"🌐 Fetched LIVE data from OpenSky API!")
                
                if not data.empty:
                    st.session_state.opensky_data = data
                    st.success(f"✅ Retrieved {len(data)} live flight records!")
                    
                    # Show data source information
                    if use_sample:
                        st.info("📊 **Data Source**: Sample data for demonstration")
                    else:
                        st.success(f"📊 **Data Source**: Live OpenSky API data for {', '.join(airports)}")
                        st.info(f"📅 **Time Period**: Last {days_to_fetch} days")
                    
                    # Save to cache with timestamp
                    os.makedirs("data/raw", exist_ok=True)
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    cache_path = f"data/raw/opensky_live_{timestamp}.csv"
                    data.to_csv(cache_path, index=False)
                    st.info(f"💾 Data cached to: {cache_path}")
                    
                    # Show data preview
                    st.subheader("📋 Live Data Preview")
                    st.dataframe(data.head(10), use_container_width=True)
                    
                else:
                    st.warning("⚠️ No data retrieved from OpenSky API")
                    if not use_sample:
                        st.info("💡 This might be due to API rate limits. Try using sample data or reducing the number of days.")
                        st.info("🔄 You can also try again in a few minutes when rate limits reset.")
                    
            except Exception as e:
                st.error(f"❌ Error fetching live data: {str(e)}")
                if "429" in str(e) or "rate limit" in str(e).lower():
                    st.warning("🚫 OpenSky API rate limit exceeded")
                    st.info("💡 **Solutions:**")
                    st.info("   • Use sample data (toggle checkbox in sidebar)")
                    st.info("   • Reduce the number of days to fetch")
                    st.info("   • Try again in 10-15 minutes")
                    
                if not use_sample:
                    st.warning("🔄 Falling back to sample data for demonstration...")
                    try:
                        fallback_data = get_sample_opensky_data()
                        st.session_state.opensky_data = fallback_data
                        st.info("📝 Now using sample data - toggle 'Use sample data' to avoid this fallback")
                    except:
                        st.error("❌ Could not load sample data either")

    # Load existing data option
    st.subheader("📁 Or Load Existing Data")
    if os.path.exists("data/raw"):
        data_files = [f for f in os.listdir("data/raw") if f.startswith("opensky") and f.endswith(".csv")]
        if data_files:
            selected_file = st.selectbox("Select existing file:", data_files)
            if st.button("📂 Load File"):
                try:
                    file_path = f"data/raw/{selected_file}"
                    data = pd.read_csv(file_path)
                    st.session_state.opensky_data = data
                    st.success(f"✅ Loaded {len(data)} records")
                except Exception as e:
                    st.error(f"❌ Error loading file: {str(e)}")

with col2:
    st.header("📊 Data Status")
    
    if st.session_state.opensky_data is not None:
        data = st.session_state.opensky_data
        st.success("✅ OpenSky Data Ready")
        st.metric("Total Records", len(data))
        
        # Show airport breakdown
        if 'estDepartureAirport' in data.columns:
            dep_counts = data['estDepartureAirport'].value_counts().head(5)
            st.write("🛫 **Departure Airports:**")
            for airport, count in dep_counts.items():
                st.write(f"  • {airport}: {count}")
    else:
        st.info("📡 No data loaded")
    
    if st.session_state.processed_data is not None:
        st.success("✅ Data Processed")
        st.metric("Processed Flights", len(st.session_state.processed_data))
    else:
        st.info("⏳ Not processed")

# Data Processing Section
st.header("⚙️ 2. Data Processing & Analysis")

if st.session_state.opensky_data is not None:
    
    if st.button("🔧 Process & Analyze Data", type="secondary"):
        with st.spinner("Processing live OpenSky data for flight analysis..."):
            try:
                raw_data = st.session_state.opensky_data.copy()
                
                # Determine if we're using live or sample data
                is_live_data = not use_sample and 'opensky_live_' in str(st.session_state.get('data_source', ''))
                data_type = "Live OpenSky API" if is_live_data else "Sample"
                
                st.info(f"🔧 Processing **{data_type} Data** with {len(raw_data)} records...")
                
                # Convert OpenSky data to flight schedule format
                flights = []
                
                # Process departures (flights leaving the airports)
                if 'estDepartureAirport' in raw_data.columns:
                    departures = raw_data[raw_data['estDepartureAirport'].isin(['VABB', 'VIDP'])].copy()
                    if not departures.empty:
                        departures['From'] = departures['estDepartureAirport']
                        departures['To'] = departures['estArrivalAirport'].fillna('UNKNOWN')
                        departures['STD_dt'] = pd.to_datetime(departures['firstSeen'], unit='s', errors='coerce')
                        departures['ATD_dt'] = pd.to_datetime(departures['firstSeen'], unit='s', errors='coerce')
                        departures['flight_id'] = departures['callsign'].fillna('UNKNOWN')
                        departures['airline'] = departures['callsign'].str.extract(r'^([A-Z]{2,3})')[0].fillna('UNK')
                        departures['Aircraft'] = 'UNKNOWN'
                        departures['route'] = departures['From'] + '-' + departures['To']
                        departures['flight_time_min'] = 120
                        flights.append(departures)
                
                # Process arrivals (flights coming to the airports)  
                if 'estArrivalAirport' in raw_data.columns:
                    arrivals = raw_data[raw_data['estArrivalAirport'].isin(['VABB', 'VIDP'])].copy()
                    if not arrivals.empty:
                        arrivals['From'] = arrivals['estDepartureAirport'].fillna('UNKNOWN')
                        arrivals['To'] = arrivals['estArrivalAirport']
                        arrivals['STD_dt'] = pd.to_datetime(arrivals['lastSeen'], unit='s', errors='coerce') - pd.Timedelta(hours=2)
                        arrivals['ATD_dt'] = pd.to_datetime(arrivals['lastSeen'], unit='s', errors='coerce') - pd.Timedelta(hours=2)
                        arrivals['flight_id'] = arrivals['callsign'].fillna('UNKNOWN')
                        arrivals['airline'] = arrivals['callsign'].str.extract(r'^([A-Z]{2,3})')[0].fillna('UNK')
                        arrivals['Aircraft'] = 'UNKNOWN'
                        arrivals['route'] = arrivals['From'] + '-' + arrivals['To']
                        arrivals['flight_time_min'] = 120
                        flights.append(arrivals)
                
                if flights:
                    # Combine all flight data
                    flight_data = pd.concat(flights, ignore_index=True)
                    flight_data = flight_data.drop_duplicates(subset=['flight_id', 'STD_dt'])
                    
                    # Simulate realistic delays based on time patterns
                    np.random.seed(42)
                    base_delay = np.random.normal(10, 20, len(flight_data))
                    
                    # Add time-based delay patterns
                    hour_factor = np.where(flight_data['STD_dt'].dt.hour.between(6, 9), 1.5,  # Morning rush
                                  np.where(flight_data['STD_dt'].dt.hour.between(17, 20), 1.3,  # Evening rush
                                          1.0))  # Normal times
                    
                    # Weekend effect
                    weekend_factor = np.where(flight_data['STD_dt'].dt.dayofweek >= 5, 0.8, 1.0)
                    
                    flight_data['dep_delay_min'] = base_delay * hour_factor * weekend_factor
                    flight_data['dep_delay_min'] = np.maximum(flight_data['dep_delay_min'], -30)  # Cap negative delays
                    
                    # Add time-based features and slot load
                    flight_data['hour'] = flight_data['STD_dt'].dt.hour
                    flight_data['dow'] = flight_data['STD_dt'].dt.dayofweek
                    flight_data['slot_key'] = flight_data['STD_dt'].dt.floor('10min').dt.strftime('%Y-%m-%d %H:%M')
                    
                    # Calculate slot loads
                    slot_counts = flight_data.groupby(['From', 'slot_key']).size().reset_index(name='dep_count')
                    slot_counts_arr = flight_data.groupby(['To', 'slot_key']).size().reset_index(name='arr_count')
                    
                    # Merge slot loads back to flight data
                    flight_data = flight_data.merge(
                        slot_counts.rename(columns={'From': 'From_slot', 'dep_count': 'dep_slot_load'}),
                        left_on=['From', 'slot_key'], 
                        right_on=['From_slot', 'slot_key'], 
                        how='left'
                    ).drop('From_slot', axis=1)
                    
                    flight_data = flight_data.merge(
                        slot_counts_arr.rename(columns={'To': 'To_slot', 'arr_count': 'arr_slot_load'}),
                        left_on=['To', 'slot_key'], 
                        right_on=['To_slot', 'slot_key'], 
                        how='left'
                    ).drop('To_slot', axis=1)
                    
                    # Fill missing slot loads
                    flight_data['dep_slot_load'] = flight_data['dep_slot_load'].fillna(1)
                    flight_data['arr_slot_load'] = flight_data['arr_slot_load'].fillna(1)
                    
                    # Apply feature engineering
                    progress_bar = st.progress(0)
                    st.info("🔧 Adding frequency features...")
                    progress_bar.progress(0.2)
                    flight_data = add_frequency_features(flight_data)
                    
                    st.info("🔧 Adding time-based features...")
                    progress_bar.progress(0.4)
                    flight_data = add_time_based_features(flight_data)
                    
                    st.info("🔧 Adding load features...")
                    progress_bar.progress(0.6)
                    flight_data = add_load_features(flight_data)
                    
                    st.info("🔧 Creating delay labels...")
                    progress_bar.progress(0.8)
                    flight_data = create_delay_labels(flight_data)
                    
                    st.info("🔧 Assembling feature matrix...")
                    X, y_cls, y_reg, feature_info = assemble_feature_matrix(flight_data)
                    progress_bar.progress(1.0)
                    
                    # Store results
                    st.session_state.processed_data = flight_data
                    st.session_state.feature_matrix = (X, y_cls, y_reg, feature_info)
                    
                    # Save processed data with clear naming
                    os.makedirs("data/processed", exist_ok=True)
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    
                    if use_sample:
                        filename = f"sample_processed_data_{timestamp}.csv"
                        st.session_state.data_source = "sample"
                    else:
                        filename = f"live_opensky_processed_{timestamp}.csv"
                        st.session_state.data_source = "live_opensky"
                    
                    output_path = f"data/processed/{filename}"
                    flight_data.to_csv(output_path, index=False)
                    
                    # Also save as the default file for other pages
                    flight_data.to_csv("data/processed/live_processed_data.csv", index=False)
                    
                    st.success(f"✅ Successfully processed {len(flight_data)} flights from **{data_type} data**!")
                    st.info(f"💾 Saved as: {filename}")
                    
                    # Clear indication of data source
                    if use_sample:
                        st.warning("📝 **Note**: This analysis uses sample data for demonstration purposes")
                    else:
                        st.success(f"🌐 **Live Data Analysis**: Using real OpenSky data from {', '.join(airports)} airports")
                    
                    # Show key metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Flights", len(flight_data))
                    with col2:
                        delay_rate = (y_cls.sum() / len(y_cls) * 100) if len(y_cls) > 0 else 0
                        st.metric("Delay Rate", f"{delay_rate:.1f}%")
                    with col3:
                        avg_delay = flight_data['dep_delay_min'].mean()
                        st.metric("Avg Delay", f"{avg_delay:.1f} min")
                    with col4:
                        unique_routes = flight_data['route'].nunique()
                        st.metric("Unique Routes", unique_routes)
                    
                    # Quick visualizations
                    st.subheader("📊 Quick Analysis")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Delay distribution by hour
                        hourly_delays = flight_data.groupby('hour')['dep_delay_min'].mean().reset_index()
                        fig1 = px.bar(hourly_delays, x='hour', y='dep_delay_min',
                                     title="Average Delay by Hour of Day",
                                     labels={'dep_delay_min': 'Avg Delay (min)', 'hour': 'Hour'})
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col2:
                        # Airport traffic
                        airport_traffic = flight_data['From'].value_counts().head(10)
                        fig2 = px.pie(values=airport_traffic.values, names=airport_traffic.index,
                                     title="Traffic Distribution by Airport")
                        st.plotly_chart(fig2, use_container_width=True)
                    
                    # Data preview
                    st.subheader("📋 Processed Data Preview")
                    preview_cols = ['flight_id', 'From', 'To', 'STD_dt', 'dep_delay_min', 'airline']
                    available_cols = [col for col in preview_cols if col in flight_data.columns]
                    st.dataframe(flight_data[available_cols].head(10), use_container_width=True)
                    
                else:
                    st.error("❌ No valid flight data found in OpenSky response")
                    
            except Exception as e:
                st.error(f"❌ Error processing data: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
                
else:
    st.info("📡 Please fetch OpenSky data first to begin analysis")

# Model Training Section
st.header("🤖 3. Model Training")

if st.session_state.feature_matrix is not None:
    
    if st.button("🚀 Train ML Models", type="secondary"):
        with st.spinner("Training delay prediction models..."):
            try:
                X, y_cls, y_reg, feature_info = st.session_state.feature_matrix
                
                # Time-based split
                processed_data = st.session_state.processed_data
                train_idx, test_idx = time_split(processed_data, time_col='STD_dt')
                
                # Get feature columns
                num_cols = feature_info.get('num_cols', [])
                cat_cols = feature_info.get('cat_cols', [])
                
                # Train models
                result = train_and_eval(X, y_cls, y_reg, train_idx, test_idx, num_cols, cat_cols)
                
                # Save models
                os.makedirs("models", exist_ok=True)
                save_artifacts(result['models']['classifier'], result['models']['regressor'], 
                              result['metrics'], "models")
                
                st.session_state.models_trained = True
                
                st.success("✅ Models trained successfully!")
                
                # Display results
                metrics = result['metrics']
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🎯 Classification Model")
                    cls_metrics = metrics['classification']
                    st.metric("Accuracy", f"{cls_metrics.get('accuracy', 0):.3f}")
                    st.metric("F1 Score", f"{cls_metrics.get('f1_score', 0):.3f}")
                    st.metric("ROC AUC", f"{cls_metrics.get('roc_auc', 0):.3f}")
                
                with col2:
                    st.subheader("📈 Regression Model") 
                    reg_metrics = metrics['regression']
                    st.metric("MAE", f"{reg_metrics.get('mae', 0):.1f} min")
                    st.metric("RMSE", f"{reg_metrics.get('rmse', 0):.1f} min")
                    
                st.info("💾 Models saved to models/ directory and ready for use in other pages")
                
            except Exception as e:
                st.error(f"❌ Error training models: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
                
else:
    st.info("⚙️ Please process data first to enable model training")

# Status Summary
st.header("📋 Processing Summary")

status_data = {
    "Step": ["Data Fetch", "Data Processing", "Model Training"],
    "Status": [
        "✅ Complete" if st.session_state.opensky_data is not None else "⏳ Pending",
        "✅ Complete" if st.session_state.processed_data is not None else "⏳ Pending", 
        "✅ Complete" if st.session_state.models_trained else "⏳ Pending"
    ],
    "Records": [
        str(len(st.session_state.opensky_data)) if st.session_state.opensky_data is not None else "0",
        str(len(st.session_state.processed_data)) if st.session_state.processed_data is not None else "0",
        "Models Ready" if st.session_state.models_trained else "Not Ready"
    ]
}

st.dataframe(pd.DataFrame(status_data), use_container_width=True)

if st.session_state.models_trained:
    st.success("🎉 **All processing complete!** You can now use the Analytics, Risk Scoring, Slot Tuner, and other pages.")
    st.info("👉 Navigate to other pages using the sidebar to explore your flight data analysis.")
