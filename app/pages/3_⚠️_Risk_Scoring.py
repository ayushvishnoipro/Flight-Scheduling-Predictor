import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.model import load_artifacts, predict_flight_delay
from core.features import prepare_prediction_features

# Page config
st.set_page_config(
    page_title="Flight Scheduler - Risk Scoring",
    page_icon="⚠️",
    layout="wide"
)

st.title("⚠️ Flight Risk Scoring & Delay Prediction")

# Load processed data and models
@st.cache_data
def load_processed_data():
    processed_path = project_root / "data" / "processed" / "flights_processed.parquet"
    if processed_path.exists():
        return pd.read_parquet(processed_path)
    return None

@st.cache_resource
def load_models():
    models_dir = project_root / "models"
    try:
        classifier, regressor, metrics = load_artifacts(str(models_dir))
        return classifier, regressor, metrics
    except:
        return None, None, {}

# Load data
df = st.session_state.get('processed_data', load_processed_data())
classifier, regressor, metrics = load_models()

if df is None or df.empty:
    st.error("No processed flight data found. Please upload and process data first.")
    st.stop()

if classifier is None or regressor is None:
    st.error("No trained models found. Please train models on the Upload & Process page first.")
    st.stop()

st.success(f"Loaded {len(df):,} flights and trained models")

# Display model performance
if metrics:
    st.header("Model Performance Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Classification Model (Delay >15min)")
        cls_metrics = metrics.get('metrics', {}).get('classification', {})
        
        if cls_metrics:
            st.metric("F1 Score", f"{cls_metrics.get('f1_score', 0):.3f}")
            st.metric("ROC-AUC", f"{cls_metrics.get('roc_auc', 0.5):.3f}")
            st.metric("Accuracy", f"{cls_metrics.get('accuracy', 0):.3f}")
    
    with col2:
        st.subheader("Regression Model (Delay Minutes)")
        reg_metrics = metrics.get('metrics', {}).get('regression', {})
        
        if reg_metrics:
            st.metric("MAE", f"{reg_metrics.get('mae', 0):.1f} min")
            st.metric("RMSE", f"{reg_metrics.get('rmse', 0):.1f} min")

st.header("Flight Risk Analysis")

# Sidebar filters
st.sidebar.header("Risk Analysis Filters")

# Risk threshold
risk_threshold = st.sidebar.slider("High Risk Threshold (%)", 30, 90, 70, 5)

# Date filter
if 'STD_dt' in df.columns and df['STD_dt'].notna().any():
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(df['STD_dt'].min().date(), df['STD_dt'].max().date()),
        min_value=df['STD_dt'].min().date(),
        max_value=df['STD_dt'].max().date()
    )
    
    if len(date_range) == 2:
        start_date, end_date = date_range
        df_filtered = df[
            (df['STD_dt'].dt.date >= start_date) & 
            (df['STD_dt'].dt.date <= end_date)
        ]
    else:
        df_filtered = df
else:
    df_filtered = df

# Generate predictions for all flights
@st.cache_data
def generate_risk_scores(_df, _classifier, _regressor):
    """Generate risk scores for all flights with improved accuracy."""
    risk_scores = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_flights = len(_df)
    batch_size = max(1, total_flights // 100)  # Update progress every 1%
    
    # Check if we have the required feature columns
    required_features = ['hour', 'airline', 'route']
    missing_features = [col for col in required_features if col not in _df.columns]
    
    if missing_features:
        st.warning(f"Missing required features: {', '.join(missing_features)}. Risk predictions may be less accurate.")
    
    for idx, (_, row) in enumerate(_df.iterrows()):
        if idx % batch_size == 0:
            progress = idx / total_flights
            progress_bar.progress(progress)
            status_text.text(f"Processing flight {idx + 1} of {total_flights}")
        
        try:
            # Prepare features for this flight with better error handling
            flight_data = {
                'flight_time_min': row.get('flight_time_min', 120),  # Default 2 hours
                'hour': row.get('hour', 12),
                'dow': row.get('dow', 1),
                'airline': str(row.get('airline', 'UNKNOWN')),
                'route': str(row.get('route', 'UNKNOWN-UNKNOWN')),
                'Aircraft': str(row.get('Aircraft', 'UNKNOWN'))
            }
            
            slot_loads = {
                'dep_slot_load': row.get('dep_slot_load', 5),
                'arr_slot_load': row.get('arr_slot_load', 5)
            }
            
            # Prepare features
            features = prepare_prediction_features(
                flight_data=flight_data,
                slot_loads=slot_loads,
                reference_df=_df
            )
            
            # Get predictions with validation
            prediction = predict_flight_delay(_classifier, _regressor, features)
            
            # Validate prediction results
            delay_prob = prediction.get('delay_probability', 0.5)
            predicted_delay = prediction.get('predicted_delay_minutes', 0.0)
            will_delay = prediction.get('will_delay_15min', False)
            
            # Sanity checks on predictions
            if delay_prob < 0 or delay_prob > 1:
                delay_prob = 0.5  # Default to uncertain
            
            if predicted_delay < 0:
                predicted_delay = 0.0
            elif predicted_delay > 300:  # Cap at 5 hours
                predicted_delay = 300.0
            
            # Create risk record
            risk_record = {
                'flight_id': str(row.get('flight_id', f'FL_{idx}')),
                'airline': str(row.get('airline', 'Unknown')),
                'route': str(row.get('route', 'Unknown')),
                'STD_dt': row.get('STD_dt'),
                'hour': int(row.get('hour', 0)),
                'dep_slot_load': float(row.get('dep_slot_load', 0)),
                'delay_probability': float(delay_prob),
                'will_delay_15min': bool(will_delay),
                'predicted_delay_minutes': float(predicted_delay),
                'actual_delay': float(row.get('dep_delay_min', np.nan)) if pd.notna(row.get('dep_delay_min')) else np.nan
            }
            
            risk_scores.append(risk_record)
            
        except Exception as e:
            # Handle errors gracefully with more realistic defaults
            st.error(f"Error processing flight {idx}: {str(e)}")
            
            # Create a more realistic default risk assessment
            hour = row.get('hour', 12)
            slot_load = row.get('dep_slot_load', 5)
            
            # Simple heuristic for default risk
            if hour in [7, 8, 9, 18, 19, 20]:  # Peak hours
                default_risk = 0.4 + (slot_load / 20)  # Higher risk during peak
            else:
                default_risk = 0.2 + (slot_load / 30)  # Lower base risk
            
            default_risk = min(0.8, max(0.1, default_risk))  # Keep between 10-80%
            
            risk_record = {
                'flight_id': str(row.get('flight_id', f'FL_{idx}')),
                'airline': str(row.get('airline', 'Unknown')),
                'route': str(row.get('route', 'Unknown')),
                'STD_dt': row.get('STD_dt'),
                'hour': int(row.get('hour', 0)),
                'dep_slot_load': float(row.get('dep_slot_load', 0)),
                'delay_probability': float(default_risk),
                'will_delay_15min': bool(default_risk > 0.5),
                'predicted_delay_minutes': float(default_risk * 30),  # Scale delay with risk
                'actual_delay': float(row.get('dep_delay_min', np.nan)) if pd.notna(row.get('dep_delay_min')) else np.nan
            }
            risk_scores.append(risk_record)
    
    progress_bar.progress(1.0)
    status_text.text("Risk scoring complete!")
    
    result_df = pd.DataFrame(risk_scores)
    
    # Validate the overall results
    avg_risk = result_df['delay_probability'].mean()
    high_risk_pct = (result_df['delay_probability'] > 0.7).mean() * 100
    
    st.info(f"📊 Risk Analysis Summary: Average risk {avg_risk:.1%}, {high_risk_pct:.1f}% high-risk flights")
    
    # If more than 50% are high risk, there might be an issue
    if high_risk_pct > 50:
        st.warning("⚠️ High percentage of flights classified as high-risk. This might indicate model overfitting or data quality issues.")
    
    return result_df

# Generate risk scores
with st.spinner("Generating risk scores for all flights..."):
    risk_df = generate_risk_scores(df_filtered, classifier, regressor)

# Cache risk scores for other pages
st.session_state.risk_scores = risk_df

# Risk distribution
st.header("Risk Distribution")

col1, col2, col3, col4 = st.columns(4)

with col1:
    high_risk_count = (risk_df['delay_probability'] * 100 >= risk_threshold).sum()
    st.metric("High Risk Flights", f"{high_risk_count} ({high_risk_count/len(risk_df)*100:.1f}%)")

with col2:
    avg_risk = risk_df['delay_probability'].mean() * 100
    st.metric("Average Risk", f"{avg_risk:.1f}%")

with col3:
    predicted_delays = (risk_df['will_delay_15min']).sum()
    st.metric("Predicted Delays", f"{predicted_delays} ({predicted_delays/len(risk_df)*100:.1f}%)")

with col4:
    avg_predicted_delay = risk_df['predicted_delay_minutes'].mean()
    st.metric("Avg Predicted Delay", f"{avg_predicted_delay:.1f} min")

# Risk distribution histogram
fig_risk_dist = px.histogram(
    risk_df,
    x='delay_probability',
    nbins=20,
    title="Distribution of Delay Probabilities",
    labels={'delay_probability': 'Delay Probability', 'count': 'Number of Flights'}
)

fig_risk_dist.add_vline(
    x=risk_threshold/100, 
    line_dash="dash", 
    line_color="red",
    annotation_text=f"High Risk Threshold ({risk_threshold}%)"
)

st.plotly_chart(fig_risk_dist, use_container_width=True)

# High risk flights table
st.header("High Risk Flights")

high_risk_flights = risk_df[risk_df['delay_probability'] * 100 >= risk_threshold].copy()
high_risk_flights = high_risk_flights.sort_values('delay_probability', ascending=False)

if not high_risk_flights.empty:
    # Format for display
    display_df = high_risk_flights.copy()
    display_df['delay_probability_pct'] = (display_df['delay_probability'] * 100).round(1)
    display_df['predicted_delay_minutes'] = display_df['predicted_delay_minutes'].round(1)
    
    if 'STD_dt' in display_df.columns:
        display_df['scheduled_time'] = display_df['STD_dt'].dt.strftime('%Y-%m-%d %H:%M')
    else:
        display_df['scheduled_time'] = 'Unknown'
    
    st.dataframe(
        display_df[[
            'flight_id', 'airline', 'route', 'scheduled_time', 
            'delay_probability_pct', 'predicted_delay_minutes', 'dep_slot_load'
        ]].rename(columns={
            'flight_id': 'Flight ID',
            'airline': 'Airline',
            'route': 'Route',
            'scheduled_time': 'Scheduled Time',
            'delay_probability_pct': 'Delay Risk (%)',
            'predicted_delay_minutes': 'Predicted Delay (min)',
            'dep_slot_load': 'Slot Load'
        }),
        use_container_width=True,
        hide_index=True
    )
    
    # Download high risk flights
    csv = display_df.to_csv(index=False)
    st.download_button(
        label="Download High Risk Flights CSV",
        data=csv,
        file_name=f"high_risk_flights_{risk_threshold}pct.csv",
        mime="text/csv"
    )
else:
    st.info(f"No flights found with delay probability ≥ {risk_threshold}%")

# Risk by hour analysis
st.header("Risk Patterns by Hour")

hourly_risk = risk_df.groupby('hour').agg({
    'delay_probability': ['mean', 'count'],
    'predicted_delay_minutes': 'mean'
}).round(3)

hourly_risk.columns = ['avg_risk', 'flight_count', 'avg_predicted_delay']
hourly_risk = hourly_risk.reset_index()
hourly_risk['avg_risk_pct'] = hourly_risk['avg_risk'] * 100

# Hourly risk chart
fig_hourly = px.bar(
    hourly_risk,
    x='hour',
    y='avg_risk_pct',
    title="Average Delay Risk by Hour of Day",
    labels={'avg_risk_pct': 'Average Delay Risk (%)', 'hour': 'Hour of Day'}
)

fig_hourly.add_hline(
    y=risk_threshold,
    line_dash="dash",
    line_color="red",
    annotation_text=f"High Risk Threshold ({risk_threshold}%)"
)

st.plotly_chart(fig_hourly, use_container_width=True)

# Risk by route analysis
st.header("Risk Analysis by Route")

if 'route' in risk_df.columns:
    route_risk = risk_df.groupby('route').agg({
        'delay_probability': ['mean', 'count'],
        'predicted_delay_minutes': 'mean'
    }).round(3)
    
    route_risk.columns = ['avg_risk', 'flight_count', 'avg_predicted_delay']
    route_risk = route_risk.reset_index()
    route_risk['avg_risk_pct'] = route_risk['avg_risk'] * 100
    
    # Filter routes with sufficient flights
    min_flights = max(5, len(risk_df) * 0.02)
    popular_routes = route_risk[route_risk['flight_count'] >= min_flights]
    
    if not popular_routes.empty:
        # Sort by risk
        popular_routes = popular_routes.sort_values('avg_risk_pct', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Highest Risk Routes")
            high_risk_routes = popular_routes.head(5)
            st.dataframe(
                high_risk_routes[['route', 'avg_risk_pct', 'avg_predicted_delay', 'flight_count']].rename(columns={
                    'route': 'Route',
                    'avg_risk_pct': 'Avg Risk (%)',
                    'avg_predicted_delay': 'Avg Predicted Delay (min)',
                    'flight_count': 'Flight Count'
                }),
                use_container_width=True,
                hide_index=True
            )
        
        with col2:
            st.subheader("Lowest Risk Routes")
            low_risk_routes = popular_routes.tail(5)
            st.dataframe(
                low_risk_routes[['route', 'avg_risk_pct', 'avg_predicted_delay', 'flight_count']].rename(columns={
                    'route': 'Route',
                    'avg_risk_pct': 'Avg Risk (%)',
                    'avg_predicted_delay': 'Avg Predicted Delay (min)',
                    'flight_count': 'Flight Count'
                }),
                use_container_width=True,
                hide_index=True
            )

# Model accuracy analysis (if actual delays available)
if 'actual_delay' in risk_df.columns and risk_df['actual_delay'].notna().any():
    st.header("Model Accuracy Analysis")
    
    # Filter flights with actual delay data
    actual_data = risk_df[risk_df['actual_delay'].notna()].copy()
    
    if len(actual_data) > 0:
        # Create actual delay classification
        actual_data['actual_delayed'] = actual_data['actual_delay'] >= 15
        
        # Confusion matrix-like analysis
        col1, col2 = st.columns(2)
        
        with col1:
            # Classification accuracy
            predicted_delayed = actual_data['will_delay_15min']
            actual_delayed = actual_data['actual_delayed']
            
            accuracy = (predicted_delayed == actual_delayed).mean()
            precision = (actual_delayed[predicted_delayed]).mean() if predicted_delayed.any() else 0
            recall = (predicted_delayed[actual_delayed]).mean() if actual_delayed.any() else 0
            
            st.metric("Classification Accuracy", f"{accuracy:.3f}")
            st.metric("Precision", f"{precision:.3f}")
            st.metric("Recall", f"{recall:.3f}")
        
        with col2:
            # Regression accuracy
            from sklearn.metrics import mean_absolute_error, mean_squared_error
            
            mae = mean_absolute_error(actual_data['actual_delay'], actual_data['predicted_delay_minutes'])
            rmse = np.sqrt(mean_squared_error(actual_data['actual_delay'], actual_data['predicted_delay_minutes']))
            
            st.metric("MAE", f"{mae:.1f} min")
            st.metric("RMSE", f"{rmse:.1f} min")
        
        # Predicted vs Actual scatter plot
        fig_accuracy = px.scatter(
            actual_data.sample(min(1000, len(actual_data))),  # Sample for performance
            x='actual_delay',
            y='predicted_delay_minutes',
            color='delay_probability',
            title="Predicted vs Actual Delay",
            labels={
                'actual_delay': 'Actual Delay (minutes)',
                'predicted_delay_minutes': 'Predicted Delay (minutes)',
                'delay_probability': 'Delay Probability'
            }
        )
        
        # Add perfect prediction line
        max_delay = max(actual_data['actual_delay'].max(), actual_data['predicted_delay_minutes'].max())
        fig_accuracy.add_scatter(
            x=[0, max_delay], 
            y=[0, max_delay], 
            mode='lines',
            line=dict(color="red", dash="dash"),
            name="Perfect Prediction",
            showlegend=True
        )
        
        st.plotly_chart(fig_accuracy, use_container_width=True)

# Individual flight risk lookup
st.header("Individual Flight Risk Lookup")

col1, col2 = st.columns(2)

with col1:
    # Flight ID search
    flight_search = st.text_input("Enter Flight ID", placeholder="e.g., AI123, 6E456")
    
    if flight_search:
        matching_flights = risk_df[risk_df['flight_id'].str.contains(flight_search, case=False, na=False)]
        
        if not matching_flights.empty:
            selected_flight = matching_flights.iloc[0]
            
            st.subheader(f"Risk Profile: {selected_flight['flight_id']}")
            
            risk_pct = selected_flight['delay_probability'] * 100
            predicted_delay = selected_flight['predicted_delay_minutes']
            
            # Risk level determination
            if risk_pct >= 70:
                risk_level = "🔴 HIGH"
                risk_color = "red"
            elif risk_pct >= 40:
                risk_level = "🟡 MEDIUM"
                risk_color = "orange"
            else:
                risk_level = "🟢 LOW"
                risk_color = "green"
            
            st.markdown(f"**Risk Level**: <span style='color: {risk_color}'>{risk_level}</span>", unsafe_allow_html=True)
            st.metric("Delay Probability", f"{risk_pct:.1f}%")
            st.metric("Predicted Delay", f"{predicted_delay:.1f} minutes")
            
            # Flight details
            if 'STD_dt' in selected_flight and pd.notna(selected_flight['STD_dt']):
                st.write(f"**Scheduled Time**: {selected_flight['STD_dt'].strftime('%Y-%m-%d %H:%M')}")
            st.write(f"**Route**: {selected_flight['route']}")
            st.write(f"**Airline**: {selected_flight['airline']}")
            st.write(f"**Slot Load**: {selected_flight['dep_slot_load']} departures")
        else:
            st.warning(f"No flights found matching '{flight_search}'")

with col2:
    # Top 10 riskiest flights
    st.subheader("Top 10 Riskiest Flights")
    
    top_risky = risk_df.nlargest(10, 'delay_probability')[['flight_id', 'route', 'delay_probability']]
    top_risky['risk_pct'] = (top_risky['delay_probability'] * 100).round(1)
    
    for idx, row in top_risky.iterrows():
        risk_pct = row['risk_pct']
        if risk_pct >= 70:
            color = "🔴"
        elif risk_pct >= 40:
            color = "🟡"
        else:
            color = "🟢"
        
        st.write(f"{color} **{row['flight_id']}** ({row['route']}): {risk_pct}%")

# Save risk scores for other pages
analytics_dir = project_root / "data" / "processed"
analytics_dir.mkdir(exist_ok=True)
risk_df.to_csv(analytics_dir / "risk_scores.csv", index=False)

st.success("Risk analysis complete! Data saved for use in other modules.")

# Model Validation Section
st.header("🔍 Model Validation & Diagnostics")

with st.expander("Model Diagnostics"):
    st.subheader("Feature Importance")
    
    # Show feature importance if available
    if hasattr(classifier, 'feature_importances_') and hasattr(classifier, 'feature_names_in_'):
        importance_df = pd.DataFrame({
            'feature': classifier.feature_names_in_,
            'importance': classifier.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        fig_importance = px.bar(
            importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title="Top 10 Most Important Features"
        )
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Model performance from training
    if metrics:
        st.subheader("Training Performance")
        train_metrics = metrics.get('metrics', {})
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Classification Metrics:**")
            cls_metrics = train_metrics.get('classification', {})
            for metric, value in cls_metrics.items():
                st.write(f"- {metric.title()}: {value:.3f}")
        
        with col2:
            st.write("**Regression Metrics:**")
            reg_metrics = train_metrics.get('regression', {})
            for metric, value in reg_metrics.items():
                st.write(f"- {metric.upper()}: {value:.1f}")
    
    # Risk distribution analysis
    st.subheader("Risk Distribution Analysis")
    
    risk_stats = {
        'Total Flights': len(risk_df),
        'Average Risk': f"{risk_df['delay_probability'].mean():.1%}",
        'Median Risk': f"{risk_df['delay_probability'].median():.1%}",
        'Risk Std Dev': f"{risk_df['delay_probability'].std():.3f}",
        'High Risk (>70%)': f"{(risk_df['delay_probability'] > 0.7).sum()} ({(risk_df['delay_probability'] > 0.7).mean():.1%})",
        'Medium Risk (30-70%)': f"{((risk_df['delay_probability'] >= 0.3) & (risk_df['delay_probability'] <= 0.7)).sum()} ({((risk_df['delay_probability'] >= 0.3) & (risk_df['delay_probability'] <= 0.7)).mean():.1%})",
        'Low Risk (<30%)': f"{(risk_df['delay_probability'] < 0.3).sum()} ({(risk_df['delay_probability'] < 0.3).mean():.1%})"
    }
    
    for stat, value in risk_stats.items():
        st.write(f"**{stat}**: {value}")
    
    # Warning if risk distribution seems unrealistic
    high_risk_pct = (risk_df['delay_probability'] > 0.7).mean()
    if high_risk_pct > 0.5:
        st.error("⚠️ **Warning**: Over 50% of flights are classified as high-risk. This suggests potential model issues:")
        st.write("- Model may be overfitted to training data")
        st.write("- Feature scaling might be incorrect")
        st.write("- Training data might not be representative")
        st.write("- Consider retraining with different parameters")
    elif high_risk_pct < 0.05:
        st.warning("⚠️ **Notice**: Very few flights are classified as high-risk. This might indicate:")
        st.write("- Model is too conservative")
        st.write("- Training data might have few delayed flights")
        st.write("- Feature engineering might need improvement")

# Risk Calibration Section
st.header("⚖️ Risk Calibration")

with st.expander("Adjust Risk Thresholds Based on Data"):
    st.write("Use these statistics to set more appropriate risk thresholds:")
    
    # Calculate percentiles
    percentiles = [50, 70, 80, 90, 95]
    risk_percentiles = {}
    
    for p in percentiles:
        risk_percentiles[f"{p}th percentile"] = f"{np.percentile(risk_df['delay_probability'], p):.1%}"
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Risk Probability Percentiles:**")
        for percentile, value in risk_percentiles.items():
            st.write(f"- {percentile}: {value}")
    
    with col2:
        st.write("**Suggested Thresholds:**")
        p70_risk = np.percentile(risk_df['delay_probability'], 70) * 100
        p80_risk = np.percentile(risk_df['delay_probability'], 80) * 100
        p90_risk = np.percentile(risk_df['delay_probability'], 90) * 100
        
        st.write(f"- **Conservative (top 30%)**: {p70_risk:.0f}%")
        st.write(f"- **Moderate (top 20%)**: {p80_risk:.0f}%")
        st.write(f"- **Aggressive (top 10%)**: {p90_risk:.0f}%")
        
        # Auto-adjust button
        threshold_option = st.selectbox(
            "Auto-adjust threshold to:",
            ["Keep current", "Conservative (top 30%)", "Moderate (top 20%)", "Aggressive (top 10%)"]
        )
        
        if threshold_option != "Keep current":
            if st.button("Apply Auto-Threshold"):
                if threshold_option == "Conservative (top 30%)":
                    st.session_state.auto_threshold = p70_risk
                elif threshold_option == "Moderate (top 20%)":
                    st.session_state.auto_threshold = p80_risk
                elif threshold_option == "Aggressive (top 10%)":
                    st.session_state.auto_threshold = p90_risk
                st.rerun()

# Use auto-threshold if set
if 'auto_threshold' in st.session_state:
    risk_threshold = st.session_state.auto_threshold
    st.info(f"📊 Using auto-adjusted threshold: {risk_threshold:.0f}%")

# Data Source Information
if 'data_source' in st.session_state:
    data_source = st.session_state.data_source
    if 'Sample' in data_source:
        st.info(f"📊 **Data Source**: {data_source} - This analysis uses realistic sample data for demonstration. For live analysis, ensure OpenSky API credentials are properly configured.")
    else:
        st.success(f"📊 **Data Source**: {data_source} - Analysis based on live flight data.")
else:
    st.warning("📊 **Data Source**: Unknown - Please verify data source on the Upload & Process page.")
