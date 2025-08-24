import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path
import yaml
from datetime import datetime, timedelta
import logging

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.etl import process_opensky_to_features
from core.opensky import backfill_week, fetch_and_cache_opensky_data, get_sample_opensky_data
from core.features import (add_frequency_features, add_time_based_features, 
                          add_load_features, create_delay_labels, assemble_feature_matrix)
from core.model import train_and_eval, save_artifacts, time_split
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Flight Scheduler - Live OpenSky Analysis",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Live OpenSky Flight Data Analysis")
st.markdown("**Real-time flight data analysis for Mumbai (VABB) and Delhi (VIDP) airports**")
st.info("🎯 This page fetches live OpenSky data and performs complete analysis including feature engineering and ML model training.")

# Session state initialization
if 'opensky_data' not in st.session_state:
    st.session_state.opensky_data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'feature_matrix' not in st.session_state:
    st.session_state.feature_matrix = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'data_source' not in st.session_state:
    st.session_state.data_source = None

# Configuration sidebar
st.sidebar.header("🔧 Configuration")
days_to_fetch = st.sidebar.slider("Days of data to fetch", 1, 14, 7)
airports = st.sidebar.multiselect(
    "Select Airports",
    ["VABB", "VIDP"],
    default=["VABB", "VIDP"]
)

use_cache = st.sidebar.checkbox("Use cached data if available", value=True)
slot_size = st.sidebar.slider("Slot size (minutes)", 5, 30, 10)
dep_capacity = st.sidebar.number_input("Departure capacity per slot", 1, 20, 5)
arr_capacity = st.sidebar.number_input("Arrival capacity per slot", 1, 20, 5)

# Data directories
data_dir = project_root / "data"
raw_dir = data_dir / "raw"
processed_dir = data_dir / "processed"
models_dir = project_root / "models"

# Ensure directories exist
for directory in [data_dir, raw_dir, processed_dir, models_dir]:
    directory.mkdir(exist_ok=True)

# Store config in session state
st.session_state.config = {
    'slot_size_minutes': slot_size,
    'capacity': {
        'departure_per_slot': dep_capacity,
        'arrival_per_slot': arr_capacity
    }
}

# Main workflow
col1, col2 = st.columns([3, 1])

with col1:
    # Step 1: Live Data Fetch
    st.header("🚀 Step 1: Fetch Live OpenSky Data")
    
    col1a, col1b = st.columns([2, 1])
    
    with col1a:
        if st.button("📡 Fetch Live Flight Data", type="primary", use_container_width=True):
            with st.spinner(f"Fetching {days_to_fetch} days of flight data from OpenSky..."):
                try:
                    # Prioritize live data fetch
                    st.info(f"🔄 Fetching live data for {', '.join(airports)} airports...")
                    data = backfill_week(airports, days=days_to_fetch)
                    
                    if not data.empty and len(data) > 10:  # Ensure meaningful data
                        st.session_state.opensky_data = data
                        st.session_state.data_source = f"Live OpenSky ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
                        st.success(f"✅ Fetched {len(data)} flight records from OpenSky API!")
                        
                        # Show data preview
                        st.subheader("📊 Live Data Preview")
                        st.dataframe(data.head(10), use_container_width=True)
                        
                        # Save to cache with timestamp
                        cache_path = raw_dir / f"opensky_live_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
                        data.to_csv(cache_path, index=False)
                        st.info(f"💾 Data cached to: {cache_path.name}")
                        
                    else:
                        st.warning("⚠️ Live data fetch returned insufficient data. Using sample data for demonstration.")
                        # Fallback to sample data but mark it clearly
                        sample_data = get_sample_opensky_data()
                        st.session_state.opensky_data = sample_data
                        st.session_state.data_source = "Sample Data (Demo)"
                        st.info(f"📝 Using {len(sample_data)} sample records for demonstration")
                        
                except Exception as e:
                    st.error(f"❌ Error fetching live data: {str(e)}")
                    st.warning("🔄 Falling back to sample data...")
                    sample_data = get_sample_opensky_data()
                    st.session_state.opensky_data = sample_data
                    st.session_state.data_source = "Sample Data (Fallback)"
                    st.info(f"📝 Using {len(sample_data)} sample records")

    with col1b:
        # Option to use cached data
        st.subheader("📁 Use Cached Data")
        data_files = []
        if raw_dir.exists():
            data_files = [f for f in os.listdir(raw_dir) if f.startswith("opensky_") and f.endswith(".csv")]
        
        if data_files:
            selected_file = st.selectbox("Cached files:", data_files, key="cached_files")
            if st.button("📂 Load", use_container_width=True):
                try:
                    file_path = raw_dir / selected_file
                    data = pd.read_csv(file_path)
                    st.session_state.opensky_data = data
                    st.session_state.data_source = f"Cached ({selected_file})"
                    st.success(f"✅ Loaded {len(data)} records")
                except Exception as e:
                    st.error(f"❌ Error loading file: {str(e)}")
        else:
            st.info("No cached files")

    # Step 2: Data Processing & Feature Engineering
    st.header("🔧 Step 2: Process & Engineer Features")
    
    if st.session_state.opensky_data is not None:
        if st.button("⚙️ Process Live Data", type="primary", use_container_width=True):
            with st.spinner("Processing OpenSky data and engineering features..."):
                try:
                    raw_data = st.session_state.opensky_data
                    
                    # Process OpenSky data to create features
                    st.info("🔄 Converting OpenSky data to flight analysis format...")
                    
                    # Use the ETL function specifically for OpenSky data
                    processed_df = process_opensky_to_features(
                        opensky_df=raw_data,
                        slot_size=slot_size
                    )
                    
                    if processed_df.empty or len(processed_df) < 5:
                        st.error("❌ Processing failed - insufficient valid flight data")
                        st.stop()
                    
                    # Add additional features
                    st.info("🔧 Engineering additional features...")
                    
                    # Add frequency features
                    processed_df = add_frequency_features(processed_df)
                    
                    # Add time-based features
                    processed_df = add_time_based_features(processed_df)
                    
                    # Add load features
                    processed_df = add_load_features(
                        processed_df, 
                        slot_size_minutes=slot_size,
                        dep_capacity=dep_capacity,
                        arr_capacity=arr_capacity
                    )
                    
                    # Create delay labels
                    processed_df = create_delay_labels(processed_df)
                    
                    # Store processed data
                    st.session_state.processed_data = processed_df
                    
                    # Save processed data
                    processed_path = processed_dir / f"flights_processed_{datetime.now().strftime('%Y%m%d_%H%M')}.parquet"
                    processed_df.to_parquet(processed_path, index=False)
                    
                    st.success(f"✅ Processing complete! {len(processed_df)} flights processed with features")
                    
                    # Show processing summary
                    col2a, col2b, col2c = st.columns(3)
                    
                    with col2a:
                        st.metric("Total Flights", len(processed_df))
                    
                    with col2b:
                        if 'dep_delay_min' in processed_df.columns:
                            valid_delays = processed_df['dep_delay_min'].notna().sum()
                            st.metric("Valid Delays", f"{valid_delays}")
                        else:
                            st.metric("Estimated Delays", len(processed_df))
                    
                    with col2c:
                        if 'dep_delay_min' in processed_df.columns:
                            avg_delay = processed_df['dep_delay_min'].mean()
                            st.metric("Avg Delay", f"{avg_delay:.1f} min")
                        else:
                            st.metric("Features", len(processed_df.columns))
                    
                    # Show processed data preview
                    st.subheader("🔍 Processed Data with Features")
                    st.dataframe(processed_df.head(), use_container_width=True)
                    
                    # Data quality report
                    with st.expander("📋 Data Quality Report"):
                        key_cols = ['flight_id', 'airline', 'route', 'STD_dt', 'dep_delay_min', 'slot_key']
                        quality_report = []
                        
                        for col in key_cols:
                            if col in processed_df.columns:
                                missing_pct = processed_df[col].isna().mean() * 100
                                unique_count = processed_df[col].nunique()
                                quality_report.append({
                                    'Column': col,
                                    'Missing %': f"{missing_pct:.1f}%",
                                    'Unique Values': unique_count
                                })
                        
                        if quality_report:
                            quality_df = pd.DataFrame(quality_report)
                            st.dataframe(quality_df, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error processing data: {str(e)}")
                    logging.error(f"Data processing error: {e}")
                    import traceback
                    st.code(traceback.format_exc())
    else:
        st.warning("⚠️ Please fetch OpenSky data first")

    # Step 3: ML Model Training
    st.header("🤖 Step 3: Train ML Models")
    
    if st.session_state.processed_data is not None:
        if st.button("🚀 Train Models", type="primary", use_container_width=True):
            with st.spinner("Training machine learning models on live data..."):
                try:
                    df = st.session_state.processed_data
                    
                    # Prepare features
                    st.info("🔧 Assembling feature matrix...")
                    X, y_cls, y_reg, metadata = assemble_feature_matrix(df)
                    
                    if len(X) == 0:
                        st.error("❌ No valid features for model training")
                        st.stop()
                    
                    st.session_state.feature_matrix = {
                        'X': X, 'y_cls': y_cls, 'y_reg': y_reg, 'metadata': metadata
                    }
                    
                    # Time-based split
                    st.info("📅 Creating time-based train/test split...")
                    train_idx, test_idx = time_split(df, 'STD_dt', test_days=2)
                    
                    if len(train_idx) == 0 or len(test_idx) == 0:
                        st.warning("⚠️ Using random split due to insufficient time data")
                        from sklearn.model_selection import train_test_split
                        train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42)
                    
                    # Train models
                    st.info("🤖 Training classification and regression models...")
                    results = train_and_eval(
                        X, y_cls, y_reg, train_idx, test_idx,
                        metadata['num_cols'], metadata['cat_cols']
                    )
                    
                    # Save models
                    save_artifacts(
                        results['models']['classifier'],
                        results['models']['regressor'],
                        results,
                        str(models_dir)
                    )
                    
                    st.session_state.models_trained = True
                    st.success("✅ Models trained successfully on live data!")
                    
                    # Display metrics
                    st.subheader("📊 Model Performance")
                    
                    col3a, col3b = st.columns(2)
                    
                    with col3a:
                        st.write("**🎯 Classification Model (Delay >15min)**")
                        cls_metrics = results['metrics']['classification']
                        st.metric("F1 Score", f"{cls_metrics['f1_score']:.3f}")
                        st.metric("ROC-AUC", f"{cls_metrics.get('roc_auc', 0):.3f}")
                        st.metric("Accuracy", f"{cls_metrics['accuracy']:.3f}")
                    
                    with col3b:
                        st.write("**📏 Regression Model (Delay Minutes)**")
                        reg_metrics = results['metrics']['regression']
                        st.metric("MAE", f"{reg_metrics['mae']:.1f} min")
                        st.metric("RMSE", f"{reg_metrics['rmse']:.1f} min")
                    
                    # Feature importance
                    with st.expander("🔍 Feature Importance (Top 10)"):
                        if results['feature_importance']['classification']:
                            st.write("**Classification Model Features:**")
                            cls_features = results['feature_importance']['classification'][:10]
                            for i, (feature, importance) in enumerate(cls_features):
                                st.write(f"{i+1}. {feature}: {importance:.3f}")
                    
                except Exception as e:
                    st.error(f"❌ Error training models: {str(e)}")
                    logging.error(f"Model training error: {e}")
                    import traceback
                    st.code(traceback.format_exc())
    else:
        st.warning("⚠️ Please process data first")

with col2:
    # Status Panel
    st.header("📊 Analysis Status")
    
    # Data source indicator
    if st.session_state.data_source:
        if "Live" in st.session_state.data_source:
            st.success(f"📡 **{st.session_state.data_source}**")
        elif "Sample" in st.session_state.data_source:
            st.warning(f"📝 **{st.session_state.data_source}**")
        else:
            st.info(f"💾 **{st.session_state.data_source}**")
    else:
        st.error("❌ No data loaded")
    
    # Data status
    if st.session_state.opensky_data is not None:
        data = st.session_state.opensky_data
        st.success("✅ Raw Data Loaded")
        st.metric("Flight Records", len(data))
        
        # Airport breakdown
        if 'estDepartureAirport' in data.columns:
            st.write("🛫 **Departures:**")
            dep_airports = data['estDepartureAirport'].value_counts().head(3)
            for airport, count in dep_airports.items():
                st.write(f"  • {airport}: {count}")
        
        if 'estArrivalAirport' in data.columns:
            st.write("🛬 **Arrivals:**")
            arr_airports = data['estArrivalAirport'].value_counts().head(3)
            for airport, count in arr_airports.items():
                st.write(f"  • {airport}: {count}")
    else:
        st.error("❌ No raw data")
    
    # Processing status
    if st.session_state.processed_data is not None:
        st.success("✅ Data Processed")
        proc_data = st.session_state.processed_data
        st.metric("Processed Flights", len(proc_data))
        st.metric("Features", len(proc_data.columns))
    else:
        st.error("❌ Not processed")
    
    # Model status
    if st.session_state.models_trained:
        st.success("✅ Models Trained")
        st.info("🎯 Ready for analytics!")
    else:
        st.error("❌ Models not trained")

# Overall Progress
st.header("🎯 Processing Progress")

progress_steps = [
    ("📡 Fetch Live Data", st.session_state.opensky_data is not None),
    ("⚙️ Process & Features", st.session_state.processed_data is not None),
    ("🤖 Train Models", st.session_state.models_trained)
]

progress_value = sum(1 for _, status in progress_steps if status) / len(progress_steps)
st.progress(progress_value)

col_steps = st.columns(len(progress_steps))
for i, (step, status) in enumerate(progress_steps):
    with col_steps[i]:
        if status:
            st.success(f"✅ {step}")
        else:
            st.error(f"⏳ {step}")

# Success message and next steps
if all(status for _, status in progress_steps):
    st.balloons()
    st.success("🎉 **Live OpenSky data analysis complete!** All processing steps finished successfully.")
    
    st.info(f"""
    **✨ Analysis Summary:**
    - **Data Source:** {st.session_state.data_source}
    - **Flights Analyzed:** {len(st.session_state.processed_data) if st.session_state.processed_data is not None else 0}
    - **Features Generated:** {len(st.session_state.processed_data.columns) if st.session_state.processed_data is not None else 0}
    - **Models Trained:** Classification & Regression
    
    **🚀 Next Steps:** Navigate to other pages to explore your live data:
    - 📊 **Analytics**: View delay patterns and slot utilization from live data
    - ⚠️ **Risk Scoring**: Get delay predictions for current flights  
    - 🕒 **Slot Tuner**: Optimize schedules using live insights
    - 🔗 **Impact**: Analyze cascading effects with current data
    - 💬 **Chatbot**: Ask questions about your live flight data
    """)

# Debug information (collapsible)
with st.expander("🔧 Debug Information"):
    st.write("**Session State Keys:**", list(st.session_state.keys()))
    st.write("**Project Root:**", str(project_root))
    st.write("**Data Directories:**", {
        "raw": str(raw_dir),
        "processed": str(processed_dir),
        "models": str(models_dir)
    })
    
    if st.session_state.processed_data is not None:
        df = st.session_state.processed_data
        st.write("**Processed Data Info:**")
        st.write(f"- Shape: {df.shape}")
        st.write(f"- Columns: {list(df.columns[:10])}...")  # First 10 columns
        st.write(f"- Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
