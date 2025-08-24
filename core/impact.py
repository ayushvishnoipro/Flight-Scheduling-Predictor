# TASK: Cascading impact analysis for flight delays
# If tail is absent, estimate potential propagation as: impact_score = predicted_delay * dep_slot_load
# Rank Top-N flights per day.

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def compute_impact(df: pd.DataFrame, reg_model=None) -> pd.DataFrame:
    """
    Compute cascading impact scores for flights.
    
    Args:
        df: Flight dataset with delay and slot information
        reg_model: Optional regression model for delay prediction
    
    Returns:
        DataFrame with impact scores and rankings
    """
    logger.info("Computing cascading impact analysis...")
    
    impact_df = df.copy()
    
    # Get predicted delays
    if reg_model is not None:
        try:
            from .features import prepare_prediction_features
            
            # Predict delays for all flights
            predicted_delays = []
            for idx, row in df.iterrows():
                try:
                    features = prepare_prediction_features(
                        flight_data=row.to_dict(),
                        slot_loads={
                            'dep_slot_load': row.get('dep_slot_load', 5),
                            'arr_slot_load': row.get('arr_slot_load', 5)
                        },
                        reference_df=df
                    )
                    delay = reg_model.predict(features)[0]
                    predicted_delays.append(max(0, delay))
                except:
                    predicted_delays.append(row.get('dep_delay_min', 0))
            
            impact_df['predicted_delay'] = predicted_delays
            
        except Exception as e:
            logger.warning(f"Could not use model for predictions: {e}")
            impact_df['predicted_delay'] = impact_df.get('dep_delay_min', 0).fillna(0)
    else:
        # Use actual delays or default
        impact_df['predicted_delay'] = impact_df.get('dep_delay_min', 0).fillna(0)
    
    # Calculate basic impact score
    slot_load = impact_df.get('dep_slot_load', 1).fillna(1)
    impact_df['impact_score'] = impact_df['predicted_delay'] * slot_load
    
    # Add additional impact factors
    impact_df = add_impact_factors(impact_df)
    
    # Calculate final weighted impact score
    impact_df['weighted_impact_score'] = (
        impact_df['impact_score'] * 
        impact_df.get('network_factor', 1) * 
        impact_df.get('time_factor', 1) *
        impact_df.get('aircraft_factor', 1)
    )
    
    # Add date for daily ranking
    if 'STD_dt' in impact_df.columns:
        impact_df['date'] = impact_df['STD_dt'].dt.date
    else:
        impact_df['date'] = datetime.now().date()
    
    # Rank by impact score
    impact_df['impact_rank'] = impact_df['weighted_impact_score'].rank(ascending=False, method='dense')
    impact_df['daily_impact_rank'] = impact_df.groupby('date')['weighted_impact_score'].rank(ascending=False, method='dense')
    
    logger.info(f"Impact analysis complete. Top impact score: {impact_df['weighted_impact_score'].max():.1f}")
    
    return impact_df

def add_impact_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Add additional factors that influence cascading impact."""
    df = df.copy()
    
    # Network connectivity factor (based on route frequency)
    if 'route_freq' in df.columns:
        # Normalize route frequency to 0.5-2.0 range
        max_freq = df['route_freq'].max()
        min_freq = df['route_freq'].min()
        if max_freq > min_freq:
            df['network_factor'] = 0.5 + 1.5 * (df['route_freq'] - min_freq) / (max_freq - min_freq)
        else:
            df['network_factor'] = 1.0
    else:
        df['network_factor'] = 1.0
    
    # Time of day factor (peak hours have higher impact)
    if 'hour' in df.columns:
        def time_impact_factor(hour):
            # Higher impact during business/peak travel hours
            if 6 <= hour <= 10 or 17 <= hour <= 21:
                return 1.5  # Peak hours
            elif 11 <= hour <= 16:
                return 1.2  # Business hours
            elif 22 <= hour <= 23 or 5 <= hour <= 6:
                return 0.8  # Early morning/late evening
            else:
                return 0.6  # Night hours
        
        df['time_factor'] = df['hour'].apply(time_impact_factor)
    else:
        df['time_factor'] = 1.0
    
    # Aircraft type factor (larger aircraft have more passengers)
    if 'Aircraft' in df.columns:
        def aircraft_impact_factor(aircraft_type):
            aircraft_str = str(aircraft_type).upper()
            
            # Wide-body aircraft (higher passenger impact)
            if any(ac in aircraft_str for ac in ['777', '787', '330', '340', '350', '380']):
                return 1.8
            # Narrow-body mainline
            elif any(ac in aircraft_str for ac in ['737', '320', '321', '319', '738', '739']):
                return 1.3
            # Regional aircraft
            elif any(ac in aircraft_str for ac in ['CR7', 'CR9', 'E70', 'E90', 'AT7', 'DH8']):
                return 0.8
            else:
                return 1.0  # Unknown/default
        
        df['aircraft_factor'] = df['Aircraft'].apply(aircraft_impact_factor)
    else:
        df['aircraft_factor'] = 1.0
    
    return df

def get_top_spreaders(impact_df: pd.DataFrame, top_n: int = 10, by_day: bool = True) -> pd.DataFrame:
    """
    Get top N flights with highest cascading impact.
    
    Args:
        impact_df: DataFrame with impact analysis
        top_n: Number of top flights to return
        by_day: Whether to get top N per day or overall
    
    Returns:
        DataFrame with top spreader flights
    """
    if by_day and 'date' in impact_df.columns:
        # Get top N per day
        top_spreaders = (
            impact_df.groupby('date')
            .apply(lambda x: x.nlargest(top_n, 'weighted_impact_score'))
            .reset_index(drop=True)
        )
    else:
        # Get top N overall
        top_spreaders = impact_df.nlargest(top_n, 'weighted_impact_score')
    
    # Select relevant columns for display
    display_cols = [
        'flight_id', 'airline', 'route', 'Aircraft',
        'STD_dt', 'predicted_delay', 'dep_slot_load',
        'impact_score', 'weighted_impact_score', 'daily_impact_rank'
    ]
    
    # Filter to available columns
    available_cols = [col for col in display_cols if col in top_spreaders.columns]
    result = top_spreaders[available_cols].copy()
    
    # Round numeric columns for readability
    numeric_cols = ['predicted_delay', 'impact_score', 'weighted_impact_score']
    for col in numeric_cols:
        if col in result.columns:
            result[col] = result[col].round(1)
    
    logger.info(f"Retrieved top {len(result)} spreader flights")
    
    return result

def analyze_cascading_patterns(impact_df: pd.DataFrame) -> Dict[str, any]:
    """
    Analyze patterns in cascading impacts.
    
    Args:
        impact_df: DataFrame with impact analysis
    
    Returns:
        Dictionary with pattern analysis
    """
    analysis = {}
    
    # Time-based patterns
    if 'hour' in impact_df.columns:
        hourly_impact = impact_df.groupby('hour')['weighted_impact_score'].agg(['mean', 'sum', 'count'])
        peak_hour = hourly_impact['sum'].idxmax()
        analysis['peak_impact_hour'] = int(peak_hour)
        analysis['peak_hour_total_impact'] = float(hourly_impact.loc[peak_hour, 'sum'])
    
    # Route-based patterns
    if 'route' in impact_df.columns:
        route_impact = impact_df.groupby('route')['weighted_impact_score'].agg(['mean', 'sum', 'count'])
        top_route = route_impact['sum'].idxmax()
        analysis['highest_impact_route'] = str(top_route)
        analysis['route_impact_score'] = float(route_impact.loc[top_route, 'sum'])
    
    # Airline-based patterns
    if 'airline' in impact_df.columns:
        airline_impact = impact_df.groupby('airline')['weighted_impact_score'].agg(['mean', 'sum', 'count'])
        top_airline = airline_impact['sum'].idxmax()
        analysis['highest_impact_airline'] = str(top_airline)
        analysis['airline_impact_score'] = float(airline_impact.loc[top_airline, 'sum'])
    
    # Overall statistics
    analysis['total_flights'] = len(impact_df)
    analysis['high_impact_flights'] = int((impact_df['weighted_impact_score'] > impact_df['weighted_impact_score'].quantile(0.9)).sum())
    analysis['avg_impact_score'] = float(impact_df['weighted_impact_score'].mean())
    analysis['max_impact_score'] = float(impact_df['weighted_impact_score'].max())
    
    # Risk distribution
    impact_df['impact_category'] = pd.cut(
        impact_df['weighted_impact_score'],
        bins=[0, 10, 50, 100, float('inf')],
        labels=['Low', 'Medium', 'High', 'Critical']
    )
    
    risk_dist = impact_df['impact_category'].value_counts()
    analysis['risk_distribution'] = {
        category: int(count) for category, count in risk_dist.items()
    }
    
    logger.info(f"Pattern analysis complete. Peak hour: {analysis.get('peak_impact_hour', 'N/A')}")
    
    return analysis

def identify_delay_propagation_chains(df: pd.DataFrame, min_delay: float = 15) -> List[Dict]:
    """
    Identify potential delay propagation chains based on timing and aircraft.
    
    This is a simplified version without tail number data.
    Uses airline + route patterns and timing to infer potential connections.
    """
    chains = []
    
    # Filter to delayed flights
    delayed_flights = df[df.get('predicted_delay', 0) >= min_delay].copy()
    
    if delayed_flights.empty:
        return chains
    
    # Sort by time
    if 'STD_dt' in delayed_flights.columns:
        delayed_flights = delayed_flights.sort_values('STD_dt')
    
    # Look for potential connections
    for idx, flight in delayed_flights.iterrows():
        potential_affected = []
        
        # Find flights by same airline within 2-6 hours
        airline = flight.get('airline', '')
        flight_time = flight.get('STD_dt')
        
        if pd.notna(flight_time) and airline:
            # Look for subsequent flights
            time_window_start = flight_time + timedelta(hours=1)
            time_window_end = flight_time + timedelta(hours=6)
            
            subsequent = delayed_flights[
                (delayed_flights['airline'] == airline) &
                (delayed_flights['STD_dt'] >= time_window_start) &
                (delayed_flights['STD_dt'] <= time_window_end)
            ]
            
            if len(subsequent) > 0:
                chain = {
                    'origin_flight': flight.get('flight_id', str(idx)),
                    'origin_delay': flight.get('predicted_delay', 0),
                    'origin_route': flight.get('route', ''),
                    'affected_count': len(subsequent),
                    'total_downstream_delay': subsequent['predicted_delay'].sum(),
                    'chain_duration_hours': (subsequent['STD_dt'].max() - flight_time).total_seconds() / 3600
                }
                chains.append(chain)
    
    # Sort by total impact
    chains.sort(key=lambda x: x['total_downstream_delay'], reverse=True)
    
    logger.info(f"Identified {len(chains)} potential delay propagation chains")
    
    return chains[:20]  # Return top 20 chains
