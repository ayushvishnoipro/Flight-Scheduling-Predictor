import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from core.impact import compute_impact, get_top_spreaders, analyze_cascading_patterns, identify_delay_propagation_chains
from core.model import load_artifacts

# Page config
st.set_page_config(
    page_title="Flight Scheduler - Impact Analysis",
    page_icon="🔗",
    layout="wide"
)

st.title("🔗 Cascading Impact Analysis")

# Load data and models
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

st.success(f"Loaded {len(df):,} flights for impact analysis")

# Sidebar configuration
st.sidebar.header("Impact Analysis Settings")

# Analysis parameters
min_delay_threshold = st.sidebar.slider("Minimum Delay for Impact (minutes)", 5, 60, 15, 5)
top_n_spreaders = st.sidebar.slider("Top N Spreaders to Show", 5, 50, 10, 5)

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

# Airport filter
if 'From' in df_filtered.columns:
    airports = df_filtered['From'].unique()
    selected_airports = st.sidebar.multiselect(
        "Airports",
        options=sorted(airports),
        default=sorted(airports)
    )
    
    if selected_airports:
        df_filtered = df_filtered[df_filtered['From'].isin(selected_airports)]

st.header("Impact Analysis Overview")

# Compute impact scores
@st.cache_data
def compute_impact_analysis(_df, _regressor):
    """Compute impact analysis with caching."""
    try:
        impact_df = compute_impact(_df, _regressor)
        return impact_df
    except Exception as e:
        st.error(f"Error computing impact analysis: {e}")
        # Fallback: create basic impact scores
        fallback_df = _df.copy()
        fallback_df['predicted_delay'] = fallback_df.get('dep_delay_min', 0).fillna(0)
        fallback_df['impact_score'] = fallback_df['predicted_delay'] * fallback_df.get('dep_slot_load', 1)
        fallback_df['weighted_impact_score'] = fallback_df['impact_score']
        return fallback_df

with st.spinner("Computing cascading impact analysis..."):
    impact_df = compute_impact_analysis(df_filtered, regressor)

# Cache for other pages
st.session_state.impact_analysis = impact_df

# Overview metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    total_predicted_delay = impact_df['predicted_delay'].sum()
    st.metric("Total Predicted Delay", f"{total_predicted_delay:.0f} min")

with col2:
    high_impact_flights = (impact_df['weighted_impact_score'] > impact_df['weighted_impact_score'].quantile(0.9)).sum()
    st.metric("High Impact Flights", f"{high_impact_flights} (Top 10%)")

with col3:
    max_impact_score = impact_df['weighted_impact_score'].max()
    st.metric("Maximum Impact Score", f"{max_impact_score:.1f}")

with col4:
    avg_impact_score = impact_df['weighted_impact_score'].mean()
    st.metric("Average Impact Score", f"{avg_impact_score:.1f}")

# Impact distribution
st.header("Impact Score Distribution")

fig_dist = px.histogram(
    impact_df,
    x='weighted_impact_score',
    nbins=30,
    title="Distribution of Weighted Impact Scores",
    labels={'weighted_impact_score': 'Weighted Impact Score', 'count': 'Number of Flights'}
)

# Add percentile lines
p90 = impact_df['weighted_impact_score'].quantile(0.9)
p95 = impact_df['weighted_impact_score'].quantile(0.95)

fig_dist.add_vline(x=p90, line_dash="dash", line_color="orange", annotation_text="90th Percentile")
fig_dist.add_vline(x=p95, line_dash="dash", line_color="red", annotation_text="95th Percentile")

st.plotly_chart(fig_dist, use_container_width=True)

# Top spreaders analysis
st.header("Top Delay Spreaders")

top_spreaders = get_top_spreaders(impact_df, top_n_spreaders, by_day=True)

if not top_spreaders.empty:
    # Cache for chatbot
    st.session_state.top_spreaders = top_spreaders
    
    # Display top spreaders table
    display_spreaders = top_spreaders.copy()
    
    # Format columns for display
    if 'STD_dt' in display_spreaders.columns:
        display_spreaders['scheduled_time'] = display_spreaders['STD_dt'].dt.strftime('%m-%d %H:%M')
    else:
        display_spreaders['scheduled_time'] = 'Unknown'
    
    # Round numeric columns
    numeric_cols = ['predicted_delay', 'impact_score', 'weighted_impact_score']
    for col in numeric_cols:
        if col in display_spreaders.columns:
            display_spreaders[col] = display_spreaders[col].round(1)
    
    st.dataframe(
        display_spreaders[[
            'flight_id', 'airline', 'route', 'scheduled_time',
            'predicted_delay', 'dep_slot_load', 'weighted_impact_score'
        ]].rename(columns={
            'flight_id': 'Flight ID',
            'airline': 'Airline',
            'route': 'Route',
            'scheduled_time': 'Scheduled Time',
            'predicted_delay': 'Predicted Delay (min)',
            'dep_slot_load': 'Slot Load',
            'weighted_impact_score': 'Impact Score'
        }),
        use_container_width=True,
        hide_index=True
    )
    
    # Download top spreaders
    csv = top_spreaders.to_csv(index=False)
    st.download_button(
        label="Download Top Spreaders CSV",
        data=csv,
        file_name=f"top_spreaders_{top_n_spreaders}.csv",
        mime="text/csv"
    )
    
    # Top spreaders visualization
    if len(top_spreaders) > 1:
        fig_spreaders = px.bar(
            top_spreaders.head(15),  # Limit for readability
            x='flight_id',
            y='weighted_impact_score',
            color='predicted_delay',
            title=f"Top {min(15, len(top_spreaders))} Flight Impact Scores",
            labels={
                'weighted_impact_score': 'Impact Score',
                'flight_id': 'Flight ID',
                'predicted_delay': 'Predicted Delay (min)'
            }
        )
        
        fig_spreaders.update_layout(
            xaxis_tickangle=-45,
            height=400
        )
        
        st.plotly_chart(fig_spreaders, use_container_width=True)

else:
    st.warning("No high-impact flights found with current filters")

# Pattern analysis
st.header("Impact Patterns Analysis")

patterns = analyze_cascading_patterns(impact_df)

if patterns:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Time-Based Patterns")
        
        if 'peak_impact_hour' in patterns:
            st.metric("Peak Impact Hour", f"{patterns['peak_impact_hour']:02d}:00")
        
        if 'peak_hour_total_impact' in patterns:
            st.metric("Peak Hour Total Impact", f"{patterns['peak_hour_total_impact']:.1f}")
        
        # Risk distribution
        if 'risk_distribution' in patterns:
            risk_dist = patterns['risk_distribution']
            
            st.subheader("Risk Distribution")
            for category, count in risk_dist.items():
                st.write(f"**{category} Risk**: {count} flights")
    
    with col2:
        st.subheader("Network Patterns")
        
        if 'highest_impact_route' in patterns:
            st.metric("Highest Impact Route", patterns['highest_impact_route'])
        
        if 'highest_impact_airline' in patterns:
            st.metric("Highest Impact Airline", patterns['highest_impact_airline'])
        
        if 'high_impact_flights' in patterns:
            st.metric("High Impact Flights", f"{patterns['high_impact_flights']} (Top 10%)")

# Hourly impact analysis
if 'hour' in impact_df.columns:
    st.header("Hourly Impact Analysis")
    
    hourly_impact = impact_df.groupby('hour').agg({
        'weighted_impact_score': ['sum', 'mean', 'count'],
        'predicted_delay': 'sum'
    }).round(1)
    
    hourly_impact.columns = ['total_impact', 'avg_impact', 'flight_count', 'total_delay']
    hourly_impact = hourly_impact.reset_index()
    
    # Hourly impact chart
    fig_hourly = px.bar(
        hourly_impact,
        x='hour',
        y='total_impact',
        title="Total Impact Score by Hour of Day",
        labels={'total_impact': 'Total Impact Score', 'hour': 'Hour of Day'}
    )
    
    st.plotly_chart(fig_hourly, use_container_width=True)
    
    # Show hourly breakdown table
    with st.expander("Hourly Impact Breakdown"):
        st.dataframe(
            hourly_impact.rename(columns={
                'hour': 'Hour',
                'total_impact': 'Total Impact',
                'avg_impact': 'Avg Impact',
                'flight_count': 'Flight Count',
                'total_delay': 'Total Delay (min)'
            }),
            use_container_width=True,
            hide_index=True
        )

# Route impact analysis
if 'route' in impact_df.columns:
    st.header("Route Impact Analysis")
    
    route_impact = impact_df.groupby('route').agg({
        'weighted_impact_score': ['sum', 'mean', 'count'],
        'predicted_delay': 'mean'
    }).round(1)
    
    route_impact.columns = ['total_impact', 'avg_impact', 'flight_count', 'avg_delay']
    route_impact = route_impact.reset_index()
    
    # Filter routes with sufficient flights
    min_flights = max(5, len(impact_df) * 0.02)
    popular_routes = route_impact[route_impact['flight_count'] >= min_flights]
    
    if not popular_routes.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Highest Impact Routes")
            top_impact_routes = popular_routes.nlargest(8, 'total_impact')
            
            st.dataframe(
                top_impact_routes[['route', 'total_impact', 'avg_impact', 'flight_count']].rename(columns={
                    'route': 'Route',
                    'total_impact': 'Total Impact',
                    'avg_impact': 'Avg Impact',
                    'flight_count': 'Flights'
                }),
                use_container_width=True,
                hide_index=True
            )
        
        with col2:
            # Route impact chart
            fig_routes = px.bar(
                top_impact_routes.head(8),
                x='route',
                y='total_impact',
                title="Total Impact by Route",
                labels={'total_impact': 'Total Impact Score', 'route': 'Route'}
            )
            
            fig_routes.update_layout(
                xaxis_tickangle=-45,
                height=400
            )
            
            st.plotly_chart(fig_routes, use_container_width=True)

# Delay propagation chains
st.header("Delay Propagation Chains")

with st.spinner("Identifying delay propagation chains..."):
    propagation_chains = identify_delay_propagation_chains(impact_df, min_delay_threshold)

if propagation_chains:
    st.success(f"Identified {len(propagation_chains)} potential delay propagation chains")
    
    # Show top chains
    st.subheader("Top Delay Propagation Chains")
    
    for i, chain in enumerate(propagation_chains[:10]):
        with st.expander(f"Chain {i+1}: {chain['origin_flight']} → {chain['affected_count']} flights"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Origin Flight**: {chain['origin_flight']}")
                st.write(f"**Origin Route**: {chain['origin_route']}")
                st.write(f"**Origin Delay**: {chain['origin_delay']:.1f} minutes")
            
            with col2:
                st.write(f"**Affected Flights**: {chain['affected_count']}")
                st.write(f"**Total Downstream Delay**: {chain['total_downstream_delay']:.1f} minutes")
                st.write(f"**Chain Duration**: {chain['chain_duration_hours']:.1f} hours")
    
    # Propagation chains summary
    total_chains = len(propagation_chains)
    total_affected = sum(chain['affected_count'] for chain in propagation_chains)
    total_downstream_delay = sum(chain['total_downstream_delay'] for chain in propagation_chains)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Chains", total_chains)
    
    with col2:
        st.metric("Total Affected Flights", total_affected)
    
    with col3:
        st.metric("Total Downstream Delay", f"{total_downstream_delay:.0f} min")

else:
    st.info("No significant delay propagation chains identified with current settings")

# Network visualization (simplified)
st.header("Flight Network Impact Visualization")

if len(impact_df) <= 100:  # Only for smaller datasets to avoid performance issues
    try:
        # Create a simplified network graph
        high_impact_subset = impact_df.nlargest(20, 'weighted_impact_score')
        
        # Group by route for network nodes
        route_impact = high_impact_subset.groupby('route').agg({
            'weighted_impact_score': 'sum',
            'flight_id': 'count'
        }).reset_index()
        
        route_impact.columns = ['route', 'total_impact', 'flight_count']
        
        # Create network visualization using plotly
        if len(route_impact) > 1:
            # Extract airports from routes
            airports = set()
            edges = []
            
            for _, row in route_impact.iterrows():
                if '-' in row['route']:
                    from_airport, to_airport = row['route'].split('-', 1)
                    airports.add(from_airport.strip())
                    airports.add(to_airport.strip())
                    edges.append((from_airport.strip(), to_airport.strip(), row['total_impact']))
            
            if airports and edges:
                # Create positions for airports
                airports_list = list(airports)
                n_airports = len(airports_list)
                
                # Simple circular layout
                import math
                pos = {}
                for i, airport in enumerate(airports_list):
                    angle = 2 * math.pi * i / n_airports
                    pos[airport] = (math.cos(angle), math.sin(angle))
                
                # Create network visualization
                fig_network = go.Figure()
                
                # Add edges
                for from_airport, to_airport, impact in edges:
                    if from_airport in pos and to_airport in pos:
                        x0, y0 = pos[from_airport]
                        x1, y1 = pos[to_airport]
                        
                        fig_network.add_trace(go.Scatter(
                            x=[x0, x1, None],
                            y=[y0, y1, None],
                            mode='lines',
                            line=dict(width=max(1, impact/50), color='lightblue'),
                            showlegend=False,
                            hoverinfo='none'
                        ))
                
                # Add nodes
                for airport in airports_list:
                    x, y = pos[airport]
                    airport_impact = route_impact[route_impact['route'].str.contains(airport)]['total_impact'].sum()
                    
                    fig_network.add_trace(go.Scatter(
                        x=[x],
                        y=[y],
                        mode='markers+text',
                        marker=dict(
                            size=max(20, airport_impact/20),
                            color=airport_impact,
                            colorscale='Reds',
                            showscale=True,
                            colorbar=dict(title="Impact Score")
                        ),
                        text=[airport],
                        textposition="middle center",
                        name=airport,
                        showlegend=False,
                        hovertemplate=f"<b>{airport}</b><br>Impact: {airport_impact:.1f}<extra></extra>"
                    ))
                
                fig_network.update_layout(
                    title="Flight Network Impact Map",
                    showlegend=False,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    height=500,
                    plot_bgcolor='white'
                )
                
                st.plotly_chart(fig_network, use_container_width=True)
                
                st.info("Network shows airports sized by impact score and connected by routes. Larger nodes and thicker edges indicate higher impact.")
    
    except Exception as e:
        st.warning(f"Could not generate network visualization: {e}")

# Recommendations
st.header("Impact Mitigation Recommendations")

if not top_spreaders.empty:
    st.subheader("Priority Actions")
    
    # Get top 5 spreaders for recommendations
    top_5_spreaders = top_spreaders.head(5)
    
    st.write("**Immediate Priority (Top 5 Impact Flights):**")
    
    for i, (_, flight) in enumerate(top_5_spreaders.iterrows()):
        flight_id = flight['flight_id']
        impact_score = flight['weighted_impact_score']
        predicted_delay = flight['predicted_delay']
        
        st.write(f"{i+1}. **{flight_id}**: Impact {impact_score:.1f}, Predicted delay {predicted_delay:.1f}min")
        
        # Simple recommendations based on impact score
        if impact_score > impact_df['weighted_impact_score'].quantile(0.95):
            st.write(f"   → 🔴 **Critical**: Consider rescheduling or additional resources")
        elif impact_score > impact_df['weighted_impact_score'].quantile(0.9):
            st.write(f"   → 🟡 **High**: Monitor closely and have contingency ready")
        else:
            st.write(f"   → 🟢 **Medium**: Standard monitoring sufficient")
    
    # General recommendations
    st.subheader("General Recommendations")
    
    high_impact_count = (impact_df['weighted_impact_score'] > impact_df['weighted_impact_score'].quantile(0.9)).sum()
    total_flights = len(impact_df)
    
    recommendations = []
    
    if high_impact_count / total_flights > 0.15:
        recommendations.append("🔴 **High Risk**: Large number of high-impact flights detected. Consider systematic schedule review.")
    
    if 'peak_impact_hour' in patterns:
        peak_hour = patterns['peak_impact_hour']
        recommendations.append(f"⏰ **Peak Hour Management**: Hour {peak_hour:02d}:00 shows highest impact. Focus mitigation efforts here.")
    
    if propagation_chains:
        avg_chain_length = np.mean([chain['affected_count'] for chain in propagation_chains])
        if avg_chain_length > 3:
            recommendations.append(f"🔗 **Chain Prevention**: Average propagation affects {avg_chain_length:.1f} flights. Improve turnaround efficiency.")
    
    if not recommendations:
        recommendations.append("✅ **Good Status**: Impact levels appear manageable with current operations.")
    
    for rec in recommendations:
        st.write(rec)

# Export impact analysis
if st.button("Export Impact Analysis"):
    # Save impact data
    impact_dir = project_root / "data" / "processed"
    impact_dir.mkdir(exist_ok=True)
    
    # Save top spreaders
    if not top_spreaders.empty:
        top_spreaders.to_csv(impact_dir / "top_spreaders.csv", index=False)
    
    # Save impact patterns
    if patterns:
        import json
        with open(impact_dir / "impact_patterns.json", 'w') as f:
            json.dump(patterns, f, indent=2, default=str)
    
    # Save propagation chains
    if propagation_chains:
        chains_df = pd.DataFrame(propagation_chains)
        chains_df.to_csv(impact_dir / "propagation_chains.csv", index=False)
    
    st.success("Impact analysis exported successfully!")

# Show current analysis scope
with st.expander("Analysis Scope"):
    st.write(f"**Flights Analyzed**: {len(impact_df):,}")
    st.write(f"**Date Range**: {df_filtered['STD_dt'].min().date()} to {df_filtered['STD_dt'].max().date()}" if 'STD_dt' in df_filtered.columns else "Date information not available")
    st.write(f"**Airports**: {', '.join(selected_airports) if 'selected_airports' in locals() and selected_airports else 'All airports'}")
    st.write(f"**Min Delay Threshold**: {min_delay_threshold} minutes")
    st.write(f"**High Impact Flights**: {high_impact_flights} (top 10%)")
