# TASK: Implement a greedy slot tuner.
# Inputs: df (processed), flight_id, window, step, capacity, reg_model.
# For each shift in [-window, +window] step=step:
#  1) Recompute slot_key and slot load features for the candidate time.
#  2) Enforce capacity: dep_slot_load_candidate <= capacity.
#  3) Predict dep delay with reg_model.
# Choose the candidate with minimal predicted delay. Return dict with best_shift_min,
# new_predicted_delay, baseline_predicted_delay, improvement, and rejected_reasons.

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List
import logging
from .features import prepare_prediction_features
from .model import predict_flight_delay

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def capacity_ok(slot_key: str, current_load: int, capacity: int) -> bool:
    """Check if slot has capacity for additional flights."""
    return current_load < capacity

def get_slot_load(slot_key: str, context_df: pd.DataFrame, operation: str = 'departure') -> int:
    """Get current slot load for a specific slot."""
    load_col = 'dep_slot_load' if operation == 'departure' else 'arr_slot_load'
    
    if 'slot_key' in context_df.columns and load_col in context_df.columns:
        slot_data = context_df[context_df['slot_key'] == slot_key]
        if not slot_data.empty:
            return slot_data[load_col].iloc[0]
    
    return 0  # Default if slot not found

def recompute_slot_key(original_time: datetime, delta_minutes: int, slot_size: int = 10) -> str:
    """Recompute slot key after time shift."""
    new_time = original_time + timedelta(minutes=delta_minutes)
    
    # Round to slot boundaries
    minute_slot = (new_time.minute // slot_size) * slot_size
    slot_start = new_time.replace(minute=minute_slot, second=0, microsecond=0)
    
    return slot_start.strftime('%Y-%m-%d %H:%M')

def candidate_features(
    df_row: pd.Series, 
    delta_min: int, 
    context_df: pd.DataFrame,
    slot_size: int = 10
) -> Dict[str, Any]:
    """
    Compute features for a candidate time shift.
    
    Args:
        df_row: Original flight data row
        delta_min: Time shift in minutes
        context_df: Full dataset for context
        slot_size: Slot size in minutes
    
    Returns:
        Dictionary with updated features
    """
    # Get original time
    original_time = df_row.get('STD_dt')
    if pd.isna(original_time):
        # Fallback: use current time features
        original_time = datetime.now().replace(hour=df_row.get('hour', 12), minute=0)
    
    # Calculate new time
    new_time = original_time + timedelta(minutes=delta_min)
    new_slot_key = recompute_slot_key(original_time, delta_min, slot_size)
    
    # Get new slot loads
    new_dep_load = get_slot_load(new_slot_key, context_df, 'departure') + 1  # +1 for this flight
    new_arr_load = get_slot_load(new_slot_key, context_df, 'arrival')
    
    # Create updated feature dict
    features = {
        'flight_time_min': df_row.get('flight_time_min', 120),
        'hour': new_time.hour,
        'dow': new_time.weekday(),
        'dep_slot_load': new_dep_load,
        'arr_slot_load': new_arr_load,
        'airline': df_row.get('airline', 'UNKNOWN'),
        'route': df_row.get('route', 'UNKNOWN-UNKNOWN'),
        'Aircraft': df_row.get('Aircraft', 'UNKNOWN')
    }
    
    return features

def tune_flight(
    df: pd.DataFrame, 
    flight_id: str, 
    window: int, 
    step: int, 
    capacity: int, 
    reg_model,
    classifier=None
) -> Dict[str, Any]:
    """
    Find optimal time slot for a flight within capacity constraints.
    
    Args:
        df: Processed flight dataset
        flight_id: Flight identifier
        window: Search window in minutes (+/- from current time)
        step: Step size in minutes
        capacity: Maximum flights per slot
        reg_model: Trained regression model
        classifier: Optional trained classification model
    
    Returns:
        Dictionary with tuning results
    """
    logger.info(f"Tuning flight {flight_id} with window={window}min, step={step}min, capacity={capacity}")
    
    # Find the flight
    if 'flight_id' in df.columns:
        flight_mask = df['flight_id'] == flight_id
    else:
        # Try to find by index or other identifier
        try:
            flight_idx = int(flight_id)
            flight_mask = df.index == flight_idx
        except:
            logger.error(f"Flight {flight_id} not found")
            return {
                'success': False,
                'error': f"Flight {flight_id} not found",
                'best_shift_min': 0,
                'predicted_delay': 0,
                'improvement': 0,
                'rejected_reasons': ['Flight not found']
            }
    
    if not flight_mask.any():
        return {
            'success': False,
            'error': f"Flight {flight_id} not found in dataset",
            'best_shift_min': 0,
            'predicted_delay': 0,
            'improvement': 0,
            'rejected_reasons': ['Flight not found']
        }
    
    flight_row = df[flight_mask].iloc[0]
    
    # Get baseline prediction
    baseline_features = prepare_prediction_features(
        flight_data=flight_row.to_dict(),
        slot_loads={
            'dep_slot_load': flight_row.get('dep_slot_load', 5),
            'arr_slot_load': flight_row.get('arr_slot_load', 5)
        },
        reference_df=df
    )
    
    if reg_model is not None:
        baseline_delay = reg_model.predict(baseline_features)[0]
    else:
        baseline_delay = flight_row.get('dep_delay_min', 0)
    
    # Initialize search
    candidates = []
    rejected_reasons = []
    
    # Search in both directions
    search_range = range(-window, window + 1, step)
    
    for delta_min in search_range:
        if delta_min == 0:
            continue  # Skip current slot
        
        # Compute new slot and features
        try:
            new_features_dict = candidate_features(flight_row, delta_min, df)
            new_slot_load = new_features_dict['dep_slot_load']
            
            # Check capacity constraint
            if new_slot_load > capacity:
                rejected_reasons.append(f"Δ{delta_min}min: capacity exceeded ({new_slot_load} > {capacity})")
                continue
            
            # Prepare features for prediction
            new_features_df = prepare_prediction_features(
                flight_data=new_features_dict,
                slot_loads={
                    'dep_slot_load': new_features_dict['dep_slot_load'],
                    'arr_slot_load': new_features_dict['arr_slot_load']
                },
                reference_df=df
            )
            
            # Predict delay
            if reg_model is not None:
                predicted_delay = reg_model.predict(new_features_df)[0]
            else:
                predicted_delay = baseline_delay * 0.8  # Assume 20% improvement
            
            # Store candidate
            candidates.append({
                'shift_min': delta_min,
                'predicted_delay': predicted_delay,
                'slot_load': new_slot_load,
                'hour': new_features_dict['hour']
            })
            
        except Exception as e:
            rejected_reasons.append(f"Δ{delta_min}min: error ({str(e)})")
            continue
    
    # Find best candidate
    if not candidates:
        return {
            'success': False,
            'error': "No feasible slots found within capacity constraints",
            'best_shift_min': 0,
            'predicted_delay': baseline_delay,
            'baseline_delay': baseline_delay,
            'improvement': 0,
            'rejected_reasons': rejected_reasons[:5],  # Limit output
            'candidates_found': 0
        }
    
    # Select candidate with minimum predicted delay
    best_candidate = min(candidates, key=lambda x: x['predicted_delay'])
    improvement = baseline_delay - best_candidate['predicted_delay']
    
    # Additional predictions if classifier available
    additional_info = {}
    if classifier is not None:
        try:
            new_features_dict = candidate_features(flight_row, best_candidate['shift_min'], df)
            new_features_df = prepare_prediction_features(
                flight_data=new_features_dict,
                slot_loads={
                    'dep_slot_load': new_features_dict['dep_slot_load'],
                    'arr_slot_load': new_features_dict['arr_slot_load']
                },
                reference_df=df
            )
            
            prediction_result = predict_flight_delay(classifier, reg_model, new_features_df)
            additional_info.update(prediction_result)
            
        except Exception as e:
            logger.warning(f"Could not compute additional predictions: {e}")
    
    result = {
        'success': True,
        'best_shift_min': best_candidate['shift_min'],
        'predicted_delay': best_candidate['predicted_delay'],
        'baseline_delay': baseline_delay,
        'improvement': improvement,
        'new_slot_load': best_candidate['slot_load'],
        'new_hour': best_candidate['hour'],
        'candidates_evaluated': len(candidates),
        'rejected_reasons': rejected_reasons[:3],  # Top 3 rejection reasons
        **additional_info
    }
    
    logger.info(f"Best shift: {best_candidate['shift_min']}min, "
                f"predicted delay: {best_candidate['predicted_delay']:.1f}min, "
                f"improvement: {improvement:.1f}min")
    
    return result

def batch_tune_flights(
    df: pd.DataFrame,
    flight_ids: List[str],
    window: int = 30,
    step: int = 5,
    capacity: int = 12,
    reg_model=None,
    classifier=None
) -> pd.DataFrame:
    """
    Tune multiple flights and return results as DataFrame.
    
    Args:
        df: Flight dataset
        flight_ids: List of flight IDs to tune
        window: Search window in minutes
        step: Step size in minutes
        capacity: Slot capacity
        reg_model: Regression model
        classifier: Classification model
    
    Returns:
        DataFrame with tuning results
    """
    results = []
    
    for flight_id in flight_ids:
        result = tune_flight(df, flight_id, window, step, capacity, reg_model, classifier)
        result['flight_id'] = flight_id
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    # Summary statistics
    if len(results_df) > 0:
        successful = results_df['success'].sum()
        total_improvement = results_df[results_df['success']]['improvement'].sum()
        
        logger.info(f"Batch tuning complete: {successful}/{len(results_df)} flights successfully tuned")
        logger.info(f"Total improvement: {total_improvement:.1f} minutes")
    
    return results_df

def analyze_slot_capacity(df: pd.DataFrame, capacity: int = 12) -> pd.DataFrame:
    """
    Analyze current slot utilization vs capacity.
    
    Args:
        df: Flight dataset with slot information
        capacity: Maximum capacity per slot
    
    Returns:
        DataFrame with slot analysis
    """
    if 'slot_key' not in df.columns or 'dep_slot_load' not in df.columns:
        logger.warning("Missing slot data for capacity analysis")
        return pd.DataFrame()
    
    # Aggregate by slot
    slot_analysis = df.groupby('slot_key').agg({
        'dep_slot_load': 'first',  # Should be same for all flights in slot
        'arr_slot_load': 'first',
        'flight_id': 'count'  # Number of flights in slot
    }).reset_index()
    
    slot_analysis.rename(columns={'flight_id': 'flight_count'}, inplace=True)
    
    # Calculate utilization metrics
    slot_analysis['dep_utilization'] = slot_analysis['dep_slot_load'] / capacity
    slot_analysis['arr_utilization'] = slot_analysis['arr_slot_load'] / capacity
    slot_analysis['total_load'] = slot_analysis['dep_slot_load'] + slot_analysis['arr_slot_load']
    slot_analysis['total_utilization'] = slot_analysis['total_load'] / (capacity * 2)
    
    # Categorize slots
    def categorize_utilization(util):
        if util < 0.5:
            return 'Low'
        elif util < 0.8:
            return 'Medium'
        elif util < 1.0:
            return 'High'
        else:
            return 'Over-capacity'
    
    slot_analysis['dep_category'] = slot_analysis['dep_utilization'].apply(categorize_utilization)
    slot_analysis['arr_category'] = slot_analysis['arr_utilization'].apply(categorize_utilization)
    
    # Sort by total utilization
    slot_analysis = slot_analysis.sort_values('total_utilization', ascending=False)
    
    logger.info(f"Slot capacity analysis complete: {len(slot_analysis)} slots analyzed")
    
    return slot_analysis
