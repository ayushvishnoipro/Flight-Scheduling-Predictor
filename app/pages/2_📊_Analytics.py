# TASK: Render two charts:
# 1) Heatmap of dep_slot_load by slot_key (rows limited to a single day) vs hour buckets for the week.
# 2) Line chart of average and 90th percentile dep_delay_min by hour (overlay).
# Also show tables: top best windows (lowest avg delay), top avoid windows (highest p90).

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Page config
st.set_page_config(
    page_title="Flight Scheduler - Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Flight Analytics Dashboard")

# Load processed data
@st.cache_data
def load_processed_data():
    # Prioritize live OpenSky data over sample data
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
                    df['STD_dt'] = pd.to_datetime(df['STD_dt'], errors='coerce')
                
                # Determine data source type
                if "live_opensky" in path.name:
                    data_source = "🌐 Live OpenSky API Data"
                elif "sample" in path.name:
                    data_source = "📝 Sample Demonstration Data"
                elif "live_processed" in path.name:
                    data_source = "📡 Live Processed Data"
                else:
                    data_source = "📊 Processed Flight Data"
                
                st.info(f"📊 **Data Source**: {data_source} ({path.name})")
                return df, data_source
            except Exception as e:
                st.warning(f"Could not load {path.name}: {str(e)}")
                continue
    
    return None, None

# Check if data exists
if 'processed_data' not in st.session_state:
    result = load_processed_data()
    if result[0] is not None:
        st.session_state.processed_data = result[0]
        st.session_state.data_source = result[1]
    else:
        st.session_state.processed_data = None
        st.session_state.data_source = None

df = st.session_state.processed_data
data_source = st.session_state.get('data_source', 'Unknown')

if df is None or df.empty:
    st.error("❌ No processed flight data found!")
    st.info("👉 Please go to the **'Live OpenSky Analysis'** page and process live data first.")
    st.info("🔧 Steps: 1) Fetch Live Flight Data → 2) Process & Analyze Data → 3) Train ML Models")
    st.stop()

# Show data source prominently
st.success(f"✅ **{data_source}** - {len(df):,} flights loaded for analysis")

# Warning if using sample data
if "sample" in data_source.lower():
    st.warning("⚠️ **Note**: Currently analyzing sample data. For real insights, fetch live data from the 'Live OpenSky Analysis' page.")

# Sidebar filters
st.sidebar.header("Filters")

# Date range filter
if 'STD_dt' in df.columns and df['STD_dt'].notna().any():
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(df['STD_dt'].min().date(), df['STD_dt'].max().date()),
        min_value=df['STD_dt'].min().date(),
        max_value=df['STD_dt'].max().date()
    )
    
    # Filter data by date range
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
    st.sidebar.warning("No valid date information found")

# Airport filter
if 'From' in df_filtered.columns:
    airports = df_filtered['From'].unique()
    selected_airports = st.sidebar.multiselect(
        "Airports",
        options=sorted(airports),
        default=sorted(airports)[:2] if len(airports) > 2 else sorted(airports)
    )
    
    if selected_airports:
        df_filtered = df_filtered[df_filtered['From'].isin(selected_airports)]

st.header("1. Slot Utilization Heatmap")

# Create slot utilization heatmap
if 'STD_dt' in df_filtered.columns and not df_filtered.empty:
    
    # Prepare data for heatmap
    df_filtered_clean = df_filtered.dropna(subset=['STD_dt'])
    
    if not df_filtered_clean.empty:
        df_filtered_clean['date'] = df_filtered_clean['STD_dt'].dt.date
        df_filtered_clean['hour'] = df_filtered_clean['STD_dt'].dt.hour
        
        # Use slot load if available, otherwise flight count
        if 'dep_slot_load' in df_filtered_clean.columns:
            value_col = 'dep_slot_load'
            title_suffix = "Slot Load"
        else:
            # Create flight count per slot
            df_filtered_clean['flight_count'] = 1
            value_col = 'flight_count'  
            title_suffix = "Flight Count"
        
        # Aggregate by date and hour
        heatmap_data = df_filtered_clean.groupby(['date', 'hour'])[value_col].sum().reset_index()
        
        if not heatmap_data.empty:
            heatmap_pivot = heatmap_data.pivot(index='date', columns='hour', values=value_col).fillna(0)
            
            # Create heatmap using Plotly
            fig_heatmap = px.imshow(
                heatmap_pivot,
                labels=dict(x="Hour of Day", y="Date", color=title_suffix),
                title=f"Airport {title_suffix} Heatmap",
                color_continuous_scale="Viridis",
                aspect="auto"
            )
            
            fig_heatmap.update_layout(
                xaxis_title="Hour of Day",
                yaxis_title="Date",
                height=400
            )
            
            st.plotly_chart(fig_heatmap, use_container_width=True)
            
            # Summary statistics if we have the data
            if value_col == 'dep_slot_load':
                col1, col2, col3 = st.columns(3)
                with col1:
                    peak_hour = heatmap_data.groupby('hour')[value_col].mean().idxmax()
                    st.metric("Peak Hour", f"{peak_hour:02d}:00")
                with col2:
                    max_load = heatmap_data[value_col].max()
                    st.metric("Max Slot Load", f"{max_load:.1f}")
                with col3:
                    avg_load = heatmap_data[value_col].mean()
                    st.metric("Average Load", f"{avg_load:.1f}")
        else:
            st.info("📊 No data available for heatmap generation")
    else:
        st.warning("⚠️ No valid datetime data found for heatmap")
else:
    st.error("❌ No datetime data available for analysis")

st.header("2. Delay Analysis by Hour")

# Create delay analysis charts
if 'dep_delay_min' in df_filtered.columns and 'hour' in df_filtered.columns:
    
    # Calculate hourly delay statistics
    hourly_stats = df_filtered.groupby('hour')['dep_delay_min'].agg([
        'mean', 'median', 'std', 
        lambda x: x.quantile(0.9), 
        lambda x: x.quantile(0.95),
        'count'
    ]).round(1)
    
    hourly_stats.columns = ['mean_delay', 'median_delay', 'std_delay', 'p90_delay', 'p95_delay', 'flight_count']
    hourly_stats = hourly_stats.reset_index()
    
    # Create dual-axis chart
    fig_delay = make_subplots(
        specs=[[{"secondary_y": True}]],
        subplot_titles=["Flight Delays by Hour of Day"]
    )
    
    # Add mean delay line
    fig_delay.add_trace(
        go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['mean_delay'],
            mode='lines+markers',
            name='Average Delay',
            line=dict(color='blue', width=3),
            marker=dict(size=8)
        ),
        secondary_y=False
    )
    
    # Add 90th percentile delay line
    fig_delay.add_trace(
        go.Scatter(
            x=hourly_stats['hour'],
            y=hourly_stats['p90_delay'],
            mode='lines+markers',
            name='90th Percentile Delay',
            line=dict(color='red', width=3, dash='dash'),
            marker=dict(size=8)
        ),
        secondary_y=False
    )
    
    # Add flight count bars
    fig_delay.add_trace(
        go.Bar(
            x=hourly_stats['hour'],
            y=hourly_stats['flight_count'],
            name='Flight Count',
            opacity=0.3,
            marker_color='lightgray'
        ),
        secondary_y=True
    )
    
    # Update layout
    fig_delay.update_xaxes(title_text="Hour of Day")
    fig_delay.update_yaxes(title_text="Delay (minutes)", secondary_y=False)
    fig_delay.update_yaxes(title_text="Number of Flights", secondary_y=True)
    
    fig_delay.update_layout(
        height=500,
        title="Flight Delays and Volume by Hour",
        legend=dict(x=0.01, y=0.99)
    )
    
    st.plotly_chart(fig_delay, use_container_width=True)
    
    # Delay statistics summary
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        overall_avg = df_filtered['dep_delay_min'].mean()
        st.metric("Overall Avg Delay", f"{overall_avg:.1f} min")
    
    with col2:
        if not hourly_stats.empty and 'mean_delay' in hourly_stats.columns:
            worst_hour = hourly_stats.loc[hourly_stats['mean_delay'].idxmax(), 'hour']
            worst_delay = hourly_stats['mean_delay'].max()
            st.metric("Worst Hour", f"{worst_hour:02d}:00 ({worst_delay:.1f}min)")
        else:
            st.metric("Worst Hour", "No data")
    
    with col3:
        if not hourly_stats.empty and 'mean_delay' in hourly_stats.columns:
            best_hour = hourly_stats.loc[hourly_stats['mean_delay'].idxmin(), 'hour']
            best_delay = hourly_stats['mean_delay'].min()
            st.metric("Best Hour", f"{best_hour:02d}:00 ({best_delay:.1f}min)")
        else:
            st.metric("Best Hour", "No data")
    
    with col4:
        on_time_rate = (df_filtered['dep_delay_min'] < 15).mean() * 100
        st.metric("On-Time Rate", f"{on_time_rate:.1f}%")

else:
    st.warning("Delay data not available for analysis")

# Best and Worst Time Windows
st.header("3. Time Window Recommendations")

col1, col2 = st.columns(2)

if 'dep_delay_min' in df_filtered.columns and 'hour' in df_filtered.columns:
    
    # Calculate best windows (lowest average delay)
    hourly_delay_stats = df_filtered.groupby('hour')['dep_delay_min'].agg(['mean', 'count', lambda x: x.quantile(0.9)]).round(1)
    hourly_delay_stats.columns = ['avg_delay_min', 'flight_count', 'p90_delay_min']
    hourly_delay_stats = hourly_delay_stats.reset_index()
    
    # Filter hours with reasonable flight count
    min_flights = max(5, len(df_filtered) * 0.01)  # At least 1% of flights or 5 flights
    hourly_delay_stats = hourly_delay_stats[hourly_delay_stats['flight_count'] >= min_flights]
    
    with col1:
        st.subheader("🟢 Best Departure Windows")
        best_windows = hourly_delay_stats.nsmallest(5, 'avg_delay_min')[['hour', 'avg_delay_min', 'flight_count']]
        best_windows['time_window'] = best_windows['hour'].apply(lambda x: f"{x:02d}:00 - {x+1:02d}:00")
        
        st.dataframe(
            best_windows[['time_window', 'avg_delay_min', 'flight_count']].rename(columns={
                'time_window': 'Time Window',
                'avg_delay_min': 'Avg Delay (min)',
                'flight_count': 'Flight Count'
            }),
            use_container_width=True,
            hide_index=True
        )
        
        # Cache best windows for chatbot
        st.session_state.best_windows = best_windows
    
    with col2:
        st.subheader("🔴 Time Windows to Avoid")
        avoid_windows = hourly_delay_stats.nlargest(5, 'p90_delay_min')[['hour', 'avg_delay_min', 'p90_delay_min', 'flight_count']]
        avoid_windows['time_window'] = avoid_windows['hour'].apply(lambda x: f"{x:02d}:00 - {x+1:02d}:00")
        
        st.dataframe(
            avoid_windows[['time_window', 'avg_delay_min', 'p90_delay_min', 'flight_count']].rename(columns={
                'time_window': 'Time Window',
                'avg_delay_min': 'Avg Delay (min)',
                'p90_delay_min': '90th Percentile (min)',
                'flight_count': 'Flight Count'
            }),
            use_container_width=True,
            hide_index=True
        )
        
        # Cache avoid windows for chatbot
        st.session_state.avoid_windows = avoid_windows

st.header("4. Route Analysis")

if 'route' in df_filtered.columns and 'dep_delay_min' in df_filtered.columns:
    
    # Route performance analysis
    route_stats = df_filtered.groupby('route')['dep_delay_min'].agg([
        'mean', 'median', 'count', 'std',
        lambda x: x.quantile(0.9)
    ]).round(1)
    
    route_stats.columns = ['avg_delay', 'median_delay', 'flight_count', 'std_delay', 'p90_delay']
    route_stats = route_stats.reset_index()
    
    # Filter routes with reasonable flight count
    min_route_flights = max(10, len(df_filtered) * 0.02)
    popular_routes = route_stats[route_stats['flight_count'] >= min_route_flights]
    
    if not popular_routes.empty:
        # Best and worst routes
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Best Performing Routes")
            best_routes = popular_routes.nsmallest(5, 'avg_delay')[['route', 'avg_delay', 'flight_count']]
            st.dataframe(
                best_routes.rename(columns={
                    'route': 'Route',
                    'avg_delay': 'Avg Delay (min)',
                    'flight_count': 'Flights'
                }),
                use_container_width=True,
                hide_index=True
            )
        
        with col2:
            st.subheader("Routes with Highest Delays")
            worst_routes = popular_routes.nlargest(5, 'avg_delay')[['route', 'avg_delay', 'p90_delay', 'flight_count']]
            st.dataframe(
                worst_routes.rename(columns={
                    'route': 'Route',
                    'avg_delay': 'Avg Delay (min)',
                    'p90_delay': '90th Percentile (min)',
                    'flight_count': 'Flights'
                }),
                use_container_width=True,
                hide_index=True
            )
        
        # Route delay distribution chart
        fig_routes = px.bar(
            popular_routes.head(10),
            x='route',
            y='avg_delay',
            title="Average Delay by Route (Top 10 by Volume)",
            labels={'avg_delay': 'Average Delay (minutes)', 'route': 'Route'}
        )
        
        fig_routes.update_layout(
            height=400,
            xaxis_tickangle=-45
        )
        
        st.plotly_chart(fig_routes, use_container_width=True)

st.header("5. Airline Performance")

if 'airline' in df_filtered.columns and 'dep_delay_min' in df_filtered.columns:
    
    # Airline performance analysis
    airline_stats = df_filtered.groupby('airline')['dep_delay_min'].agg([
        'mean', 'median', 'count', 'std',
        lambda x: (x >= 15).mean() * 100  # Delayed flight percentage
    ]).round(1)
    
    airline_stats.columns = ['avg_delay', 'median_delay', 'flight_count', 'std_delay', 'delayed_pct']
    airline_stats = airline_stats.reset_index()
    
    # Filter airlines with reasonable flight count
    min_airline_flights = max(20, len(df_filtered) * 0.05)
    major_airlines = airline_stats[airline_stats['flight_count'] >= min_airline_flights]
    
    if not major_airlines.empty:
        # Airline performance chart
        fig_airlines = px.scatter(
            major_airlines,
            x='avg_delay',
            y='delayed_pct',
            size='flight_count',
            hover_data=['airline', 'median_delay'],
            title="Airline Performance: Average Delay vs Delayed Flight Percentage",
            labels={
                'avg_delay': 'Average Delay (minutes)',
                'delayed_pct': 'Delayed Flights (%)',
                'flight_count': 'Number of Flights'
            }
        )
        
        fig_airlines.update_layout(height=400)
        st.plotly_chart(fig_airlines, use_container_width=True)
        
        # Airline rankings
        st.subheader("Airline Performance Rankings")
        
        # Calculate composite score (lower is better)
        major_airlines['performance_score'] = (
            major_airlines['avg_delay'] * 0.4 + 
            major_airlines['delayed_pct'] * 0.6
        )
        
        airline_rankings = major_airlines.sort_values('performance_score')[
            ['airline', 'avg_delay', 'delayed_pct', 'flight_count']
        ]
        
        st.dataframe(
            airline_rankings.rename(columns={
                'airline': 'Airline',
                'avg_delay': 'Avg Delay (min)',
                'delayed_pct': 'Delayed Flights (%)',
                'flight_count': 'Total Flights'
            }),
            use_container_width=True,
            hide_index=True
        )

# Data export section
st.header("6. Export Analytics")

if st.button("Generate Analytics Report"):
    # Prepare summary data for chatbot and other pages
    analytics_summary = {
        'total_flights': len(df_filtered),
        'avg_delay': df_filtered['dep_delay_min'].mean() if 'dep_delay_min' in df_filtered.columns else 0,
        'on_time_rate': (df_filtered['dep_delay_min'] < 15).mean() * 100 if 'dep_delay_min' in df_filtered.columns else 0,
        'peak_hour': hourly_stats.loc[hourly_stats['mean_delay'].idxmax(), 'hour'] if 'hourly_stats' in locals() else None,
        'best_hour': hourly_stats.loc[hourly_stats['mean_delay'].idxmin(), 'hour'] if 'hourly_stats' in locals() else None
    }
    
    # Store in session state for other pages
    st.session_state.analytics_summary = analytics_summary
    
    # Save analytics tables
    analytics_dir = project_root / "data" / "processed"
    analytics_dir.mkdir(exist_ok=True)
    
    if 'best_windows' in st.session_state:
        st.session_state.best_windows.to_csv(analytics_dir / "best_windows.csv", index=False)
    
    if 'avoid_windows' in st.session_state:
        st.session_state.avoid_windows.to_csv(analytics_dir / "avoid_windows.csv", index=False)
    
    st.success("Analytics report generated and saved!")

# Display current filters
with st.expander("Current Filters"):
    st.write(f"**Date Range**: {date_range if 'date_range' in locals() else 'All dates'}")
    st.write(f"**Airports**: {selected_airports if 'selected_airports' in locals() else 'All airports'}")
    st.write(f"**Filtered Dataset**: {len(df_filtered):,} flights")
    st.write(f"**Original Dataset**: {len(df):,} flights")
