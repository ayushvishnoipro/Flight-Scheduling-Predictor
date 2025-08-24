import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import warnings

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.tuner import tune_flight, batch_tune_flights, analyze_slot_capacity
from core.model import load_artifacts

warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Flight Scheduler - Slot Tuner",
    page_icon="🕒",
    layout="wide"
)

st.title("🕒 Flight Slot Tuner & Schedule Optimizer")
st.markdown("""
**Optimize flight schedules to minimize delays while respecting airport capacity constraints.**

This tool finds better departure times for flights by:
- 🔍 Searching for alternative time slots within a configurable window
- ⚖️ Respecting airport slot capacity limitations  
- 🤖 Using ML models to predict delay improvements
- 📊 Providing detailed analysis and recommendations
""")

# Load data and models with error handling
@st.cache_data
def load_processed_data():
    """Load processed flight data with prioritization."""
    data_paths = [
        # Look for live OpenSky data first
        project_root / "data" / "processed" / "live_processed_data.csv",
        # Then timestamped live data
        *sorted((project_root / "data" / "processed").glob("live_opensky_processed_*.csv"), reverse=True),
        # Sample data as fallback
        *sorted((project_root / "data" / "processed").glob("sample_processed_data_*.csv"), reverse=True),
        # Legacy processed data
        project_root / "data" / "processed" / "processed_flight_data.csv",
        project_root / "data" / "processed" / "flights_processed.parquet"
    ]
    
    for path in data_paths:
        if path.exists():
            try:
                if path.suffix == '.parquet':
                    df = pd.read_parquet(path)
                else:
                    df = pd.read_csv(path)
                    if 'STD_dt' in df.columns:
                        df['STD_dt'] = pd.to_datetime(df['STD_dt'], errors='coerce')
                
                # Ensure required columns exist
                required_cols = ['flight_id', 'dep_delay_min', 'hour', 'dow']
                missing_cols = [col for col in required_cols if col not in df.columns]
                
                if missing_cols:
                    st.warning(f"Missing columns in {path.name}: {missing_cols}")
                    continue
                    
                return df, path.name
            except Exception as e:
                st.warning(f"Could not load {path.name}: {str(e)}")
                continue
    
    return None, None

@st.cache_resource
def load_models():
    """Load trained models with error handling."""
    models_dir = project_root / "models"
    try:
        classifier, regressor, metrics = load_artifacts(str(models_dir))
        return classifier, regressor, metrics
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, {}

# Helper function to safely convert numpy types
def safe_convert(value):
    """Convert numpy types to Python native types for Streamlit compatibility."""
    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)
    elif isinstance(value, (np.floating, np.float64, np.float32)):
        return float(value)
    elif pd.isna(value):
        return 0
    return value

# Load data
data_result = st.session_state.get('processed_data'), st.session_state.get('data_source')
if data_result[0] is None:
    data_result = load_processed_data()

df, data_source = data_result
classifier, regressor, metrics = load_models()

# Data validation
if df is None or df.empty:
    st.error("❌ **No processed flight data found.**")
    st.info("Please process data first using the 'Upload & Process' or 'Live OpenSky Analysis' pages.")
    st.stop()

if regressor is None:
    st.error("❌ **No trained regression model found.**")
    st.info("Please train models first using the data processing pages.")
    st.stop()

# Data info
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📊 Flights Available", f"{len(df):,}")
with col2:
    st.metric("📅 Date Range", f"{(df['STD_dt'].max() - df['STD_dt'].min()).days + 1}" if 'STD_dt' in df.columns else "N/A")
with col3:
    st.metric("🏢 Airports", df['From'].nunique() if 'From' in df.columns else "N/A")

st.success(f"✅ **Data Source**: {data_source or 'Session data'}")
st.success("✅ **Models loaded successfully**")

# Configuration sidebar
st.sidebar.header("⚙️ Tuning Parameters")

# Tuning window and step
tuning_window = st.sidebar.slider("🔍 Search Window (±minutes)", 15, 120, 30, 5)
tuning_step = st.sidebar.slider("⏱️ Step Size (minutes)", 1, 15, 5, 1)

# Capacity constraints
dep_capacity = st.sidebar.slider("🛫 Departure Capacity per Slot", 4, 24, 12, 1)
arr_capacity = st.sidebar.slider("🛬 Arrival Capacity per Slot", 4, 24, 12, 1)

st.sidebar.markdown("---")
st.sidebar.header("🎯 Flight Selection")

# Date filter
if 'STD_dt' in df.columns and df['STD_dt'].notna().any():
    available_dates = sorted(df['STD_dt'].dt.date.unique())
    selected_date = st.sidebar.selectbox(
        "📅 Select Date",
        options=available_dates,
        index=0 if available_dates else 0
    )
    
    df_date_filtered = df[df['STD_dt'].dt.date == selected_date]
else:
    st.sidebar.warning("⚠️ No valid date information found")
    df_date_filtered = df
    selected_date = None

# Airport filter
if 'From' in df.columns:
    airports = ['All'] + sorted(df['From'].unique().tolist())
    selected_airport = st.sidebar.selectbox("🏢 Select Airport", airports)
    
    if selected_airport != 'All':
        df_date_filtered = df_date_filtered[df_date_filtered['From'] == selected_airport]

# Additional filters
st.sidebar.subheader("🔧 Additional Filters")

# Delay threshold filter
if 'dep_delay_min' in df.columns:
    min_delay = st.sidebar.slider(
        "⏰ Minimum Current Delay (minutes)", 
        0, 
        int(df['dep_delay_min'].max()) if df['dep_delay_min'].max() > 0 else 60, 
        10
    )
    df_date_filtered = df_date_filtered[df_date_filtered['dep_delay_min'] >= min_delay]

# Show filtered data info
st.sidebar.markdown("---")
st.sidebar.metric("✅ Flights to Optimize", len(df_date_filtered))

# Main content area
tab1, tab2, tab3 = st.tabs(["🎯 Individual Tuning", "📦 Batch Optimization", "📊 Slot Analysis"])

with tab1:
    st.header("🎯 Individual Flight Tuning")
    
    if len(df_date_filtered) == 0:
        st.warning("No flights match the selected filters.")
    else:
        # Flight selection
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Create a more informative flight list
            if 'flight_id' in df_date_filtered.columns:
                flight_options = df_date_filtered['flight_id'].tolist()
            else:
                flight_options = [f"Flight_{i}" for i in df_date_filtered.index]
            
            selected_flight_id = st.selectbox(
                "🛩️ Select Flight to Optimize",
                options=flight_options,
                help="Choose a flight to find its optimal departure time"
            )
        
        with col2:
            # Show flight details
            if selected_flight_id:
                if 'flight_id' in df_date_filtered.columns:
                    flight_row = df_date_filtered[df_date_filtered['flight_id'] == selected_flight_id].iloc[0]
                else:
                    flight_idx = int(selected_flight_id.split('_')[1])
                    flight_row = df_date_filtered[df_date_filtered.index == flight_idx].iloc[0]
                
                st.info(f"""
                **Current Details:**
                - Airline: {flight_row.get('airline', 'N/A')}
                - Route: {flight_row.get('From', 'N/A')} → {flight_row.get('To', 'N/A')}
                - Current Delay: {safe_convert(flight_row.get('dep_delay_min', 0)):.1f} min
                - Scheduled Hour: {safe_convert(flight_row.get('hour', 0)):02d}:00
                """)
        
        # Tuning action
        if st.button("🚀 Find Optimal Time Slot", type="primary", key="single_tune"):
            with st.spinner("🔍 Searching for optimal time slot..."):
                try:
                    result = tune_flight(
                        df=df_date_filtered,
                        flight_id=selected_flight_id,
                        window=tuning_window,
                        step=tuning_step,
                        capacity=dep_capacity,
                        reg_model=regressor,
                        classifier=classifier
                    )
                    
                    # Display results
                    if result.get('success', False):
                        improvement = safe_convert(result.get('improvement', 0))
                        shift_min = safe_convert(result.get('best_shift_min', 0))
                        
                        st.success("✅ **Optimization Successful!**")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("⏰ Optimal Shift", f"{shift_min:+d} min")
                        with col2:
                            st.metric("📉 Delay Reduction", f"{improvement:.1f} min")
                        with col3:
                            st.metric("🎯 New Predicted Delay", f"{safe_convert(result.get('predicted_delay', 0)):.1f} min")
                        with col4:
                            st.metric("⚡ Improvement %", f"{(improvement/max(result.get('baseline_delay', 1), 1)*100):.1f}%")
                        
                        # Additional details
                        st.subheader("📊 Optimization Details")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Search Results:**")
                            st.write(f"• Candidates evaluated: {result.get('candidates_evaluated', 0)}")
                            st.write(f"• New time slot load: {safe_convert(result.get('new_slot_load', 0))} flights")
                            st.write(f"• New departure hour: {safe_convert(result.get('new_hour', 0)):02d}:XX")
                        
                        with col2:
                            if result.get('rejected_reasons'):
                                st.write("**Top Rejection Reasons:**")
                                for reason in result.get('rejected_reasons', [])[:3]:
                                    st.write(f"• {reason}")
                    
                    else:
                        st.error("❌ **Optimization Failed**")
                        error_msg = result.get('error', 'Unknown error')
                        st.write(f"**Reason:** {error_msg}")
                        
                        if result.get('rejected_reasons'):
                            st.write("**Why alternatives were rejected:**")
                            for reason in result.get('rejected_reasons', [])[:5]:
                                st.write(f"• {reason}")
                
                except Exception as e:
                    st.error(f"❌ **Error during optimization:** {str(e)}")

with tab2:
    st.header("📦 Batch Flight Optimization")
    
    if len(df_date_filtered) == 0:
        st.warning("No flights match the selected filters.")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Batch size selection
            max_flights = min(len(df_date_filtered), 50)  # Limit to prevent long processing
            batch_size = st.slider("🔢 Number of flights to optimize", 1, max_flights, min(10, max_flights))
            
            # Selection strategy
            strategy = st.radio(
                "📋 Flight Selection Strategy",
                ["Most Delayed", "Random Sample", "First N flights"],
                help="Choose how to select flights for batch optimization"
            )
        
        with col2:
            st.info(f"""
            **Batch Configuration:**
            - Search window: ±{tuning_window} minutes
            - Step size: {tuning_step} minutes  
            - Capacity limit: {dep_capacity} flights/slot
            - Total flights available: {len(df_date_filtered)}
            """)
        
        if st.button("🚀 Start Batch Optimization", type="primary", key="batch_tune"):
            with st.spinner(f"🔄 Optimizing {batch_size} flights..."):
                try:
                    # Select flights based on strategy
                    if strategy == "Most Delayed" and 'dep_delay_min' in df_date_filtered.columns:
                        selected_flights = df_date_filtered.nlargest(batch_size, 'dep_delay_min')
                    elif strategy == "Random Sample":
                        selected_flights = df_date_filtered.sample(n=batch_size, random_state=42)
                    else:  # First N flights
                        selected_flights = df_date_filtered.head(batch_size)
                    
                    # Get flight IDs
                    if 'flight_id' in selected_flights.columns:
                        flight_ids = selected_flights['flight_id'].tolist()
                    else:
                        flight_ids = [f"Flight_{i}" for i in selected_flights.index]
                    
                    # Run batch optimization
                    results_df = batch_tune_flights(
                        df=df_date_filtered,
                        flight_ids=flight_ids,
                        window=tuning_window,
                        step=tuning_step,
                        capacity=dep_capacity,
                        reg_model=regressor,
                        classifier=classifier
                    )
                    
                    # Store results in session state
                    st.session_state.tuner_results = results_df
                    
                    # Display summary
                    if not results_df.empty:
                        successful = safe_convert(results_df['success'].sum())
                        total_flights = len(results_df)
                        
                        # Calculate improvements safely
                        successful_results = results_df[results_df['success'] == True]
                        if not successful_results.empty and 'improvement' in successful_results.columns:
                            total_improvement = safe_convert(successful_results['improvement'].sum())
                            avg_improvement = safe_convert(successful_results['improvement'].mean())
                        else:
                            total_improvement = 0
                            avg_improvement = 0
                        
                        st.success("✅ **Batch Optimization Complete!**")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("✅ Successful", f"{successful}/{total_flights}")
                        with col2:
                            st.metric("⏱️ Total Savings", f"{total_improvement:.1f} min")
                        with col3:
                            st.metric("📊 Average Improvement", f"{avg_improvement:.1f} min")
                        with col4:
                            success_rate = (successful / total_flights * 100) if total_flights > 0 else 0
                            st.metric("📈 Success Rate", f"{success_rate:.1f}%")
                        
                        # Show detailed results
                        st.subheader("📋 Detailed Results")
                        
                        # Filter and display results
                        display_cols = ['flight_id', 'success', 'best_shift_min', 'improvement', 'predicted_delay']
                        available_cols = [col for col in display_cols if col in results_df.columns]
                        
                        if available_cols:
                            display_df = results_df[available_cols].copy()
                            
                            # Safe conversion for display
                            for col in ['best_shift_min', 'improvement', 'predicted_delay']:
                                if col in display_df.columns:
                                    display_df[col] = display_df[col].apply(safe_convert)
                            
                            st.dataframe(display_df, use_container_width=True)
                        
                        # Success analysis
                        if successful > 0:
                            st.subheader("🎯 Top Optimization Wins")
                            successful_df = results_df[results_df['success'] == True]
                            if 'improvement' in successful_df.columns and not successful_df.empty:
                                top_improvements = successful_df.nlargest(5, 'improvement')
                                for _, row in top_improvements.iterrows():
                                    improvement = safe_convert(row.get('improvement', 0))
                                    shift = safe_convert(row.get('best_shift_min', 0))
                                    st.write(f"• **{row['flight_id']}**: {improvement:.1f} min saved (shift: {shift:+d} min)")
                    
                    else:
                        st.error("❌ No optimization results generated")
                
                except Exception as e:
                    st.error(f"❌ **Error during batch optimization:** {str(e)}")
                    st.write("Please check your data and try again.")

with tab3:
    st.header("📊 Slot Capacity Analysis")
    
    if len(df_date_filtered) == 0:
        st.warning("No flights available for analysis.")
    else:
        # Run slot analysis
        try:
            with st.spinner("📊 Analyzing slot capacity..."):
                capacity_analysis = analyze_slot_capacity(
                    df_date_filtered, 
                    dep_capacity=dep_capacity, 
                    arr_capacity=arr_capacity
                )
            
            if not capacity_analysis.empty:
                # Convert numpy types safely
                for col in capacity_analysis.columns:
                    if capacity_analysis[col].dtype in ['int64', 'float64']:
                        capacity_analysis[col] = capacity_analysis[col].apply(safe_convert)
                
                # Summary metrics
                over_capacity_slots = safe_convert((capacity_analysis['dep_utilization'] > 1.0).sum())
                max_utilization = safe_convert(capacity_analysis['dep_utilization'].max())
                avg_utilization = safe_convert(capacity_analysis['dep_utilization'].mean())
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("🚨 Over-Capacity Slots", over_capacity_slots)
                with col2:
                    st.metric("📈 Max Utilization", f"{max_utilization:.1%}")
                with col3:
                    st.metric("📊 Avg Utilization", f"{avg_utilization:.1%}")
                
                # Capacity visualization
                st.subheader("📈 Slot Utilization Chart")
                
                fig = go.Figure()
                
                # Add utilization line
                fig.add_scatter(
                    x=capacity_analysis['slot_key'],
                    y=capacity_analysis['dep_utilization'],
                    mode='lines+markers',
                    name='Departure Utilization',
                    line=dict(color='blue', width=2)
                )
                
                # Add capacity threshold line
                fig.add_hline(y=1.0, line_dash="dash", line_color="red", 
                             annotation_text="Capacity Threshold")
                
                fig.update_layout(
                    title="Slot Utilization vs Capacity",
                    xaxis_title="Time Slot",
                    yaxis_title="Utilization (% of Capacity)",
                    hovermode='x unified',
                    height=400
                )
                
                fig.update_xaxis(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed slot table
                st.subheader("📋 Detailed Slot Analysis")
                
                # Highlight problematic slots
                styled_df = capacity_analysis.copy()
                
                # Format display
                display_columns = ['slot_key', 'dep_flights', 'dep_utilization']
                if all(col in styled_df.columns for col in display_columns):
                    display_df = styled_df[display_columns].copy()
                    display_df['dep_utilization'] = display_df['dep_utilization'].apply(lambda x: f"{safe_convert(x):.1%}")
                    
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        column_config={
                            "slot_key": "Time Slot",
                            "dep_flights": "Flights",
                            "dep_utilization": "Utilization"
                        }
                    )
                
                # Store results for other components
                st.session_state.slot_analysis = capacity_analysis
                
            else:
                st.warning("Could not analyze slot capacity. Please check your data.")
        
        except Exception as e:
            st.error(f"❌ **Error during slot analysis:** {str(e)}")

# Summary and recommendations
st.header("💡 Optimization Summary & Recommendations")

if 'tuner_results' in st.session_state and not st.session_state.tuner_results.empty:
    results_summary = st.session_state.tuner_results
    
    successful = safe_convert(results_summary['success'].sum())
    total_flights = len(results_summary)
    
    # Safe calculation of improvements
    successful_results = results_summary[results_summary['success'] == True]
    if not successful_results.empty and 'improvement' in successful_results.columns:
        total_improvement = safe_convert(successful_results['improvement'].sum())
        avg_improvement = safe_convert(successful_results['improvement'].mean())
    else:
        total_improvement = 0
        avg_improvement = 0
    
    if successful > 0:
        st.success(f"""
        **🎯 Optimization Summary:**
        - ✅ Successfully optimized **{successful}** out of **{total_flights}** flights
        - ⏱️ Total potential time savings: **{total_improvement:.1f} minutes**
        - 📊 Average improvement per successful optimization: **{avg_improvement:.1f} minutes**
        - 📈 Success rate: **{(successful/total_flights*100):.1f}%**
        """)
    else:
        st.warning("No flights were successfully optimized.")
    
    # Recommendations
    st.subheader("📝 Actionable Recommendations")
    
    recommendations = []
    
    if successful / total_flights < 0.5:
        recommendations.append("⚠️ **Low success rate detected** - Consider increasing departure capacity or redistributing flights to less congested periods.")
    
    if 'slot_analysis' in st.session_state:
        capacity_analysis = st.session_state.slot_analysis
        over_capacity_count = safe_convert((capacity_analysis['dep_utilization'] > 1.0).sum())
        if over_capacity_count > 0:
            recommendations.append(f"🚨 **{over_capacity_count} time slots are over capacity** - Priority should be redistributing flights from these peak periods.")
    
    if total_improvement > 0:
        recommendations.append(f"✅ **Implement the optimizations** - You could save up to {total_improvement:.1f} minutes of total delays.")
    
    if avg_improvement > 5:
        recommendations.append("🎯 **High impact potential** - The average improvement is significant, suggesting good optimization opportunities.")
    
    if not recommendations:
        recommendations.append("📊 **Continue monitoring** - Current schedule appears well-optimized under existing constraints.")
    
    for rec in recommendations:
        st.write(rec)
    
    # Best performing optimizations
    if successful > 0 and 'improvement' in successful_results.columns:
        st.subheader("🏆 Top Optimization Opportunities")
        best_optimizations = successful_results.nlargest(5, 'improvement')
        
        for i, (_, opt) in enumerate(best_optimizations.iterrows(), 1):
            improvement = safe_convert(opt.get('improvement', 0))
            shift = safe_convert(opt.get('best_shift_min', 0))
            st.write(f"{i}. **{opt['flight_id']}**: {improvement:.1f} minutes saved by shifting {shift:+d} minutes")

else:
    st.info("💡 **Run batch optimization to see detailed summary and recommendations.**")
    
    # General recommendations without optimization results
    st.subheader("📝 General Recommendations")
    st.write("""
    **Getting Started:**
    1. 🎯 Use **Individual Tuning** to optimize specific high-delay flights
    2. 📦 Use **Batch Optimization** to process multiple flights efficiently  
    3. 📊 Monitor **Slot Analysis** to identify capacity bottlenecks
    4. 🔄 Iterate with different parameters to find optimal settings
    
    **Best Practices:**
    - Start with flights that have the highest current delays
    - Focus on peak traffic periods (typically morning and evening)
    - Balance optimization goals with operational constraints
    - Regularly review and adjust capacity parameters
    """)

# Cache analysis results for chatbot
if 'slot_analysis' in st.session_state:
    # Results are already cached in session state
    pass
