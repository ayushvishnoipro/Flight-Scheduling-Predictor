# TASK: Build feature engineering pipeline
# Add frequency features and assemble feature matrix for ML models

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def add_frequency_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add airline_freq and route_freq (weekly counts)."""
    df = df.copy()
    
    # Calculate airline frequency (flights per week)
    if 'airline' in df.columns:
        airline_counts = df['airline'].value_counts()
        df['airline_freq'] = df['airline'].map(airline_counts).fillna(1)
    else:
        df['airline_freq'] = 1
        logger.warning("Airline column not found, using default frequency")
    
    # Calculate route frequency (flights per week)
    if 'route' in df.columns:
        route_counts = df['route'].value_counts()
        df['route_freq'] = df['route'].map(route_counts).fillna(1)
    else:
        df['route_freq'] = 1
        logger.warning("Route column not found, using default frequency")
    
    logger.info(f"Added frequency features: {len(df['airline'].unique())} airlines, {len(df['route'].unique())} routes")
    return df

def add_time_based_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add additional time-based features for better modeling."""
    df = df.copy()
    
    if 'STD_dt' in df.columns:
        # Hour categories
        df['hour_category'] = pd.cut(
            df['hour'], 
            bins=[0, 6, 12, 18, 24], 
            labels=['Night', 'Morning', 'Afternoon', 'Evening'],
            include_lowest=True
        )
        
        # Weekend indicator
        df['is_weekend'] = (df['dow'] >= 5).astype(int)
        
        # Peak hour indicator (6-10 AM, 6-10 PM)
        df['is_peak_hour'] = (
            ((df['hour'] >= 6) & (df['hour'] <= 10)) |
            ((df['hour'] >= 18) & (df['hour'] <= 22))
        ).astype(int)
        
        # Rush hour indicator (7-9 AM, 5-8 PM)
        df['is_rush_hour'] = (
            ((df['hour'] >= 7) & (df['hour'] <= 9)) |
            ((df['hour'] >= 17) & (df['hour'] <= 20))
        ).astype(int)
        
        logger.info("Added time-based categorical features")
    
    return df

def add_load_features(df: pd.DataFrame, slot_size_minutes: int = 15, 
                     dep_capacity: int = 12, arr_capacity: int = 12) -> pd.DataFrame:
    """Add slot load ratio and congestion features."""
    df = df.copy()
    
    # Total slot load
    if 'dep_slot_load' in df.columns and 'arr_slot_load' in df.columns:
        df['total_slot_load'] = df['dep_slot_load'] + df['arr_slot_load']
        
        # Load ratios using provided capacities
        df['dep_load_ratio'] = (df['dep_slot_load'] / dep_capacity).clip(0, 2)  # Cap at 200%
        df['arr_load_ratio'] = (df['arr_slot_load'] / arr_capacity).clip(0, 2)
        df['total_load_ratio'] = (df['total_slot_load'] / (dep_capacity + arr_capacity)).clip(0, 1)
        
        # Congestion indicators (80% of capacity threshold)
        df['is_congested_dep'] = (df['dep_slot_load'] > dep_capacity * 0.8).astype(int)
        df['is_congested_arr'] = (df['arr_slot_load'] > arr_capacity * 0.8).astype(int)
        
        logger.info(f"Added slot load and congestion features (slot_size: {slot_size_minutes}min, dep_cap: {dep_capacity}, arr_cap: {arr_capacity})")
    else:
        # Default values if load data not available
        df['total_slot_load'] = 1
        df['dep_load_ratio'] = 0.1
        df['arr_load_ratio'] = 0.1
        df['total_load_ratio'] = 0.1
        df['is_congested_dep'] = 0
        df['is_congested_arr'] = 0
        logger.warning("Slot load columns not found, using defaults")
    
    return df

def create_delay_labels(df: pd.DataFrame, delay_threshold: int = 15) -> pd.DataFrame:
    """Create delay classification and regression labels."""
    df = df.copy()
    
    if 'dep_delay_min' in df.columns:
        # Classification label: delayed if >= threshold minutes
        df['delayed_15'] = (df['dep_delay_min'] >= delay_threshold).astype(int)
        
        # Regression label: clipped delay for training stability
        df['dep_delay_clipped'] = df['dep_delay_min'].clip(0, 120)  # Cap at 2 hours
        
        # Delay severity categories
        def categorize_delay(delay):
            if pd.isna(delay):
                return 'Unknown'
            elif delay < 0:
                return 'Early'
            elif delay < 15:
                return 'On-time'
            elif delay < 60:
                return 'Moderate'
            else:
                return 'Severe'
        
        df['delay_category'] = df['dep_delay_min'].apply(categorize_delay)
        
        # Log delay statistics
        valid_delays = df['dep_delay_min'].dropna()
        if len(valid_delays) > 0:
            mean_delay = valid_delays.mean()
            median_delay = valid_delays.median()
            delayed_pct = (df['delayed_15'] == 1).mean() * 100
            
            logger.info(f"Delay statistics - Mean: {mean_delay:.1f}min, Median: {median_delay:.1f}min, Delayed >={delay_threshold}min: {delayed_pct:.1f}%")
    else:
        df['delayed_15'] = 0
        df['dep_delay_clipped'] = 0
        df['delay_category'] = 'Unknown'
        logger.warning("Departure delay column not found")
    
    return df

def assemble_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict]:
    """
    Assemble feature matrix for ML models.
    
    Returns:
        X: Feature matrix
        y_cls: Classification target (delayed_15)
        y_reg: Regression target (dep_delay_clipped)
        metadata: Dictionary with column information and statistics
    """
    logger.info("Assembling feature matrix for ML models")
    
    # Add all feature engineering
    df = add_frequency_features(df)
    df = add_time_based_features(df)
    df = add_load_features(df)
    df = create_delay_labels(df)
    
    # Define feature columns
    numeric_cols = [
        'flight_time_min', 'hour', 'dow', 
        'dep_slot_load', 'arr_slot_load', 'total_slot_load',
        'dep_load_ratio', 'arr_load_ratio', 'total_load_ratio',
        'airline_freq', 'route_freq'
    ]
    
    categorical_cols = [
        'airline', 'route', 'Aircraft', 
        'hour_category', 'delay_category',
        'is_weekend', 'is_peak_hour', 'is_rush_hour',
        'is_congested_dep', 'is_congested_arr'
    ]
    
    # Filter to available columns
    available_numeric = [col for col in numeric_cols if col in df.columns]
    available_categorical = [col for col in categorical_cols if col in df.columns]
    
    # Select features and targets
    feature_cols = available_numeric + available_categorical
    X = df[feature_cols].copy()
    
    # Handle targets
    if 'delayed_15' in df.columns:
        y_cls = df['delayed_15'].copy()
    else:
        y_cls = pd.Series([0] * len(df), index=df.index)
        logger.warning("Classification target not available, using zeros")
    
    if 'dep_delay_clipped' in df.columns:
        y_reg = df['dep_delay_clipped'].copy()
    else:
        y_reg = pd.Series([0] * len(df), index=df.index)
        logger.warning("Regression target not available, using zeros")
    
    # Basic cleaning for ML
    # Convert categorical columns to string type
    for col in available_categorical:
        X[col] = X[col].astype(str)
    
    # Fill numeric NaNs with median
    for col in available_numeric:
        if X[col].isna().any():
            median_val = X[col].median()
            X[col] = X[col].fillna(median_val)
            logger.info(f"Filled {col} NaNs with median: {median_val}")
    
    # Fill categorical NaNs with 'Unknown'
    for col in available_categorical:
        X[col] = X[col].fillna('Unknown')
    
    # Create metadata
    metadata = {
        'num_cols': available_numeric,
        'cat_cols': available_categorical,
        'feature_count': len(feature_cols),
        'sample_count': len(X),
        'target_distribution': {
            'delayed_pct': y_cls.mean() * 100,
            'mean_delay': y_reg.mean(),
            'median_delay': y_reg.median()
        },
        'feature_stats': {
            col: {
                'unique_count': X[col].nunique(),
                'missing_pct': X[col].isna().mean() * 100
            } for col in feature_cols
        }
    }
    
    logger.info(f"Feature matrix assembled: {len(X)} samples, {len(feature_cols)} features")
    logger.info(f"Numeric features: {len(available_numeric)}, Categorical features: {len(available_categorical)}")
    
    return X, y_cls, y_reg, metadata

def prepare_prediction_features(
    flight_data: Dict, 
    slot_loads: Dict,
    reference_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Prepare feature vector for a single flight prediction.
    
    Args:
        flight_data: Dictionary with flight information
        slot_loads: Dictionary with slot load information
        reference_df: Reference DataFrame for frequency calculations
    
    Returns:
        Single-row DataFrame ready for prediction
    """
    # Create base feature vector
    features = {
        'flight_time_min': flight_data.get('flight_time_min', 120),
        'hour': flight_data.get('hour', 12),
        'dow': flight_data.get('dow', 1),
        'dep_slot_load': slot_loads.get('dep_slot_load', 5),
        'arr_slot_load': slot_loads.get('arr_slot_load', 5),
        'airline': flight_data.get('airline', 'UNKNOWN'),
        'route': flight_data.get('route', 'UNKNOWN-UNKNOWN'),
        'Aircraft': flight_data.get('Aircraft', 'UNKNOWN')
    }
    
    # Calculate derived features
    features['total_slot_load'] = features['dep_slot_load'] + features['arr_slot_load']
    features['dep_load_ratio'] = features['dep_slot_load'] / 12
    features['arr_load_ratio'] = features['arr_slot_load'] / 12
    features['total_load_ratio'] = features['total_slot_load'] / 24
    
    # Time-based features
    hour = features['hour']
    dow = features['dow']
    
    if hour <= 6:
        features['hour_category'] = 'Night'
    elif hour <= 12:
        features['hour_category'] = 'Morning'
    elif hour <= 18:
        features['hour_category'] = 'Afternoon'
    else:
        features['hour_category'] = 'Evening'
    
    features['is_weekend'] = int(dow >= 5)
    features['is_peak_hour'] = int((6 <= hour <= 10) or (18 <= hour <= 22))
    features['is_rush_hour'] = int((7 <= hour <= 9) or (17 <= hour <= 20))
    features['is_congested_dep'] = int(features['dep_slot_load'] > 9)
    features['is_congested_arr'] = int(features['arr_slot_load'] > 9)
    
    # Frequency features (use reference data if available)
    if reference_df is not None:
        if 'airline' in reference_df.columns:
            airline_freq = reference_df['airline'].value_counts().get(features['airline'], 1)
            features['airline_freq'] = airline_freq
        
        if 'route' in reference_df.columns:
            route_freq = reference_df['route'].value_counts().get(features['route'], 1)
            features['route_freq'] = route_freq
    else:
        features['airline_freq'] = 10  # Default frequency
        features['route_freq'] = 5
    
    # Add placeholder delay category for consistency
    features['delay_category'] = 'Unknown'
    
    # Convert to DataFrame
    df = pd.DataFrame([features])
    
    return df
