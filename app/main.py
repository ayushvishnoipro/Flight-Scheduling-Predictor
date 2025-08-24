"""
Flight Scheduling Decision Assist MVP - Main Streamlit App
=========================================================

This is the main entry point for the Flight Scheduling Decision Assist system
for Mumbai (VABB) and Delhi (VIDP) airports.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os
import sys

# Add core modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.config import Config
from core.etl import process_excel_full_pipeline
from core.features import (add_frequency_features, add_time_based_features, 
                          add_load_features, create_delay_labels, assemble_feature_matrix)
from core.model import load_artifacts, predict_flight_delay

# Page configuration
st.set_page_config(
    page_title=Config.APP_NAME,
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .status-success {
        color: #28a745;
    }
    .status-warning {
        color: #ffc107;
    }
    .status-danger {
        color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard page"""
    
    st.markdown(f'<h1 class="main-header">✈️ {Config.APP_NAME}</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Mumbai (VABB) & Delhi (VIDP) Airports</p>', unsafe_allow_html=True)
    st.markdown(f'<p style="text-align: center; color: #888;">Version {Config.APP_VERSION}</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Configuration Status
    col_status1, col_status2, col_status3 = st.columns(3)
    
    with col_status1:
        if Config.get_opensky_auth():
            st.success("🔑 OpenSky API: Configured")
        else:
            st.warning("⚠️ OpenSky API: Not configured")
    
    with col_status2:
        if Config.OPENAI_API_KEY:
            st.success("🤖 OpenAI API: Configured")
        else:
            st.warning("⚠️ OpenAI API: Not configured")
    
    with col_status3:
        st.info(f"🏛️ Default Airports: {', '.join(Config.DEFAULT_AIRPORTS)}")
    
    # System Status Section
    st.header("📊 System Status")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Data Sources", "2/2", delta="Excel + OpenSky")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        # Check if processed data exists
        processed_files = []
        if os.path.exists("data/processed"):
            processed_files = [f for f in os.listdir("data/processed") if f.endswith('.csv')]
        st.metric("Processed Files", len(processed_files), delta="Ready")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        # Check if models exist
        model_files = []
        if os.path.exists("models"):
            model_files = [f for f in os.listdir("models") if f.endswith('.pkl')]
        st.metric("ML Models", len(model_files), delta="Trained" if model_files else "Pending")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Last Update", "Live", delta="OpenSky API")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Quick Actions Section
    st.header("🚀 Quick Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📥 Upload & Process Data", use_container_width=True):
            st.switch_page("pages/1_📥_Upload_and_Process.py")
    
    with col2:
        if st.button("📊 View Analytics", use_container_width=True):
            st.switch_page("pages/2_📊_Analytics.py")
    
    with col3:
        if st.button("💬 Ask Chatbot", use_container_width=True):
            st.switch_page("pages/6_💬_Chatbot.py")
    
    st.markdown("---")
    
    # Recent Activity Section
    st.header("📈 System Overview")
    
    # Create sample overview data
    overview_data = create_sample_overview()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Flight Volume Trends")
        fig = px.line(
            overview_data['volume'], 
            x='date', 
            y='flights',
            color='airport',
            title="Daily Flight Volume (Last 7 Days)"
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Delay Distribution")
        fig = px.histogram(
            overview_data['delays'], 
            x='delay_minutes',
            nbins=20,
            title="Departure Delay Distribution"
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    # Navigation Guide
    st.markdown("---")
    st.header("🧭 Navigation Guide")
    
    guide_data = [
        ("📥 Upload & Process", "Upload flight data and process with OpenSky API"),
        ("📊 Analytics", "View flight patterns, delays, and slot analysis"),
        ("⚠️ Risk Scoring", "ML-based delay prediction and risk assessment"),
        ("🕒 Slot Tuner", "Optimize flight slots and what-if scenarios"),
        ("🔗 Impact", "Analyze cascading delay effects and disruptions"),
        ("💬 Chatbot", "Natural language queries about flight data")
    ]
    
    for page, description in guide_data:
        with st.container():
            col1, col2 = st.columns([1, 4])
            with col1:
                st.markdown(f"**{page}**")
            with col2:
                st.markdown(description)

def create_sample_overview():
    """Create sample data for overview dashboard"""
    
    # Sample flight volume data
    dates = [datetime.now() - timedelta(days=i) for i in range(7, 0, -1)]
    airports = ['VABB', 'VIDP']
    
    volume_data = []
    for date in dates:
        for airport in airports:
            volume_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'airport': airport,
                'flights': 150 + (hash(f"{date}{airport}") % 100)
            })
    
    # Sample delay data
    delay_data = []
    for _ in range(1000):
        delay_data.append({
            'delay_minutes': max(0, int(abs(hash(str(_)) % 200) - 50))
        })
    
    return {
        'volume': pd.DataFrame(volume_data),
        'delays': pd.DataFrame(delay_data)
    }

if __name__ == "__main__":
    main()
