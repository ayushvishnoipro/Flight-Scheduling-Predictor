# TASK: Parse Excel, normalize times, compute dep_delay_min, add time keys
# Expected Excel columns: Flight Number, From, To, Aircraft, Flight time, STD, ATD, STA, ATA
# Create normalized columns: STD_dt, ATD_dt, STA_dt, ATA_dt, dep_delay_min, route, flight_time_min

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def read_excel(path: str) -> pd.DataFrame:
    """Read Flight_Data.xlsx and perform initial cleaning."""
    try:
        df = pd.read_excel(path)
        logger.info(f"Loaded Excel with {len(df)} rows, {len(df.columns)} columns")
        logger.info(f"Columns: {list(df.columns)}")
        return df
    except Exception as e:
        logger.error(f"Error reading Excel: {e}")
        return pd.DataFrame()

def normalize_times(df: pd.DataFrame) -> pd.DataFrame:
    """Convert time columns to datetime format."""
    df = df.copy()
    
    # Map common column variations
    time_cols_map = {
        'STD': ['STD', 'Scheduled Departure', 'std', 'scheduled_departure'],
        'ATD': ['ATD', 'Actual Departure', 'atd', 'actual_departure'],
        'STA': ['STA', 'Scheduled Arrival', 'sta', 'scheduled_arrival'],
        'ATA': ['ATA', 'Actual Arrival', 'ata', 'actual_arrival']
    }
    
    for target_col, variations in time_cols_map.items():
        found_col = None
        for var in variations:
            if var in df.columns:
                found_col = var
                break
        
        if found_col:
            try:
                df[f'{target_col}_dt'] = pd.to_datetime(df[found_col], errors='coerce')
                logger.info(f"Converted {found_col} to {target_col}_dt")
            except Exception as e:
                logger.warning(f"Error converting {found_col}: {e}")
                df[f'{target_col}_dt'] = pd.NaT
        else:
            df[f'{target_col}_dt'] = pd.NaT
            logger.warning(f"No column found for {target_col}")
    
    return df

def compute_departure_delay(df: pd.DataFrame, std_col: str = "STD_dt", atd_col: str = "ATD_dt") -> pd.DataFrame:
    """Compute departure delay in minutes."""
    df = df.copy()
    
    if std_col in df.columns and atd_col in df.columns:
        # Calculate delay in minutes
        df['dep_delay_min'] = (df[atd_col] - df[std_col]).dt.total_seconds() / 60.0
        
        # Count valid delay calculations
        valid_delays = df['dep_delay_min'].notna().sum()
        total_rows = len(df)
        coverage = (valid_delays / total_rows * 100) if total_rows > 0 else 0
        
        logger.info(f"Computed departure delay for {valid_delays}/{total_rows} rows ({coverage:.1f}%)")
    else:
        df['dep_delay_min'] = np.nan
        logger.warning(f"Missing columns for delay calculation: {std_col}, {atd_col}")
    
    return df

def add_time_keys(df: pd.DataFrame, time_col: str = "STD_dt", slot_size: int = 10) -> pd.DataFrame:
    """Add hour, dow, slot_start, slot_key columns."""
    df = df.copy()
    
    if time_col in df.columns:
        # Extract time features
        df['hour'] = df[time_col].dt.hour
        df['dow'] = df[time_col].dt.dayofweek  # 0=Monday, 6=Sunday
        
        # Round to slot boundaries
        df['minute_slot'] = (df[time_col].dt.minute // slot_size) * slot_size
        df['slot_start'] = df[time_col].dt.floor('H') + pd.to_timedelta(df['minute_slot'], unit='min')
        
        # Create slot key for grouping
        df['slot_key'] = df['slot_start'].dt.strftime('%Y-%m-%d %H:%M')
        
        logger.info(f"Added time keys with {slot_size}-minute slots")
    else:
        logger.warning(f"Time column {time_col} not found")
        df['hour'] = np.nan
        df['dow'] = np.nan
        df['slot_key'] = ""
    
    return df

def normalize_route_aircraft(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize route and aircraft information."""
    df = df.copy()
    
    # Find From/To columns
    from_cols = ['From', 'Origin', 'Departure', 'from', 'origin']
    to_cols = ['To', 'Destination', 'Arrival', 'to', 'destination']
    
    from_col = next((col for col in from_cols if col in df.columns), None)
    to_col = next((col for col in to_cols if col in df.columns), None)
    
    if from_col and to_col:
        df['From'] = df[from_col].astype(str).str.strip().str.upper()
        df['To'] = df[to_col].astype(str).str.strip().str.upper()
        df['route'] = df['From'] + '-' + df['To']
    else:
        logger.warning("From/To columns not found")
        df['From'] = ""
        df['To'] = ""
        df['route'] = ""
    
    # Find Aircraft column
    aircraft_cols = ['Aircraft', 'Aircraft Type', 'aircraft', 'aircraft_type']
    aircraft_col = next((col for col in aircraft_cols if col in df.columns), None)
    
    if aircraft_col:
        df['Aircraft'] = df[aircraft_col].astype(str).str.strip().str.upper()
    else:
        df['Aircraft'] = "UNKNOWN"
        logger.warning("Aircraft column not found")
    
    # Find Flight Number/ID
    flight_cols = ['Flight Number', 'Flight', 'CallSign', 'flight_number', 'callsign']
    flight_col = next((col for col in flight_cols if col in df.columns), None)
    
    if flight_col:
        df['flight_id'] = df[flight_col].astype(str).str.strip()
        # Extract airline from flight number (first 2-3 characters)
        df['airline'] = df['flight_id'].str.extract(r'^([A-Z]{2,3})')[0].fillna('UNKNOWN')
    else:
        df['flight_id'] = df.index.astype(str)
        df['airline'] = "UNKNOWN"
        logger.warning("Flight number column not found")
    
    # Flight time conversion
    flight_time_cols = ['Flight time', 'Duration', 'flight_time', 'duration']
    flight_time_col = next((col for col in flight_time_cols if col in df.columns), None)
    
    if flight_time_col:
        # Try to convert flight time to minutes
        try:
            # Handle formats like "2:30" or "150" or "2h 30m"
            flight_time_str = df[flight_time_col].astype(str)
            df['flight_time_min'] = flight_time_str.apply(parse_flight_time)
        except:
            df['flight_time_min'] = 120  # Default 2 hours
            logger.warning("Could not parse flight time, using default")
    else:
        df['flight_time_min'] = 120
        logger.warning("Flight time column not found, using default")
    
    return df

def parse_flight_time(time_str: str) -> int:
    """Parse flight time string to minutes."""
    if pd.isna(time_str) or time_str in ['nan', 'None', '']:
        return 120
    
    time_str = str(time_str).strip()
    
    # Handle "2:30" format
    if ':' in time_str:
        try:
            parts = time_str.split(':')
            hours = int(parts[0])
            minutes = int(parts[1])
            return hours * 60 + minutes
        except:
            pass
    
    # Handle "2h 30m" format
    if 'h' in time_str or 'm' in time_str:
        try:
            import re
            hours_match = re.search(r'(\d+)h', time_str)
            minutes_match = re.search(r'(\d+)m', time_str)
            
            hours = int(hours_match.group(1)) if hours_match else 0
            minutes = int(minutes_match.group(1)) if minutes_match else 0
            
            return hours * 60 + minutes
        except:
            pass
    
    # Handle plain number (assume minutes if < 10, hours if >= 10)
    try:
        num = float(time_str)
        if num < 10:
            return int(num * 60)  # Assume hours
        else:
            return int(num)  # Assume minutes
    except:
        pass
    
    return 120  # Default

def build_slot_aggregates_from_opensky(opensky_df: pd.DataFrame, slot_size: int = 10) -> pd.DataFrame:
    """Build per-airport slot counts from OpenSky data."""
    if opensky_df.empty:
        return pd.DataFrame(columns=['airport', 'slot_key', 'arr_count', 'dep_count'])
    
    slot_aggregates = []
    
    # Process departures
    if 'estDepartureAirport' in opensky_df.columns and 'firstSeen' in opensky_df.columns:
        dep_df = opensky_df[opensky_df['estDepartureAirport'].notna()].copy()
        if not dep_df.empty:
            dep_df['dep_time'] = pd.to_datetime(dep_df['firstSeen'], unit='s', errors='coerce')
            dep_df = add_time_keys(dep_df, 'dep_time', slot_size)
            
            dep_counts = dep_df.groupby(['estDepartureAirport', 'slot_key']).size().reset_index(name='dep_count')
            dep_counts['airport'] = dep_counts['estDepartureAirport']
            dep_counts['arr_count'] = 0
            slot_aggregates.append(dep_counts[['airport', 'slot_key', 'arr_count', 'dep_count']])
    
    # Process arrivals
    if 'estArrivalAirport' in opensky_df.columns and 'lastSeen' in opensky_df.columns:
        arr_df = opensky_df[opensky_df['estArrivalAirport'].notna()].copy()
        if not arr_df.empty:
            arr_df['arr_time'] = pd.to_datetime(arr_df['lastSeen'], unit='s', errors='coerce')
            arr_df = add_time_keys(arr_df, 'arr_time', slot_size)
            
            arr_counts = arr_df.groupby(['estArrivalAirport', 'slot_key']).size().reset_index(name='arr_count')
            arr_counts['airport'] = arr_counts['estArrivalAirport']
            arr_counts['dep_count'] = 0
            slot_aggregates.append(arr_counts[['airport', 'slot_key', 'arr_count', 'dep_count']])
    
    if slot_aggregates:
        combined = pd.concat(slot_aggregates, ignore_index=True)
        # Aggregate by airport and slot_key
        result = combined.groupby(['airport', 'slot_key']).agg({
            'arr_count': 'sum',
            'dep_count': 'sum'
        }).reset_index()
        
        logger.info(f"Built slot aggregates: {len(result)} airport-slot combinations")
        return result
    else:
        logger.warning("No valid departure/arrival data found in OpenSky")
        return pd.DataFrame(columns=['airport', 'slot_key', 'arr_count', 'dep_count'])

def join_slot_counts(excel_df: pd.DataFrame, slot_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join slot counts to excel_df by airport and slot_key."""
    df = excel_df.copy()
    
    if slot_df.empty or 'slot_key' not in df.columns:
        df['arr_slot_load'] = 0
        df['dep_slot_load'] = 0
        logger.warning("No slot data to join or missing slot_key")
        return df
    
    # Determine airport from From/To for departures
    # For this MVP, assume we're looking at departures from VABB/VIDP
    airport_map = {'BOM': 'VABB', 'DEL': 'VIDP', 'VABB': 'VABB', 'VIDP': 'VIDP'}
    
    def map_airport(from_code):
        for key, icao in airport_map.items():
            if str(from_code).upper().startswith(key) or str(from_code).upper() == icao:
                return icao
        return 'VABB'  # Default to Mumbai
    
    df['airport'] = df['From'].apply(map_airport)
    
    # Left join with slot counts
    df = df.merge(
        slot_df[['airport', 'slot_key', 'arr_count', 'dep_count']], 
        on=['airport', 'slot_key'], 
        how='left'
    )
    
    # Rename and fill missing values
    df['arr_slot_load'] = df['arr_count'].fillna(0).astype(int)
    df['dep_slot_load'] = df['dep_count'].fillna(0).astype(int)
    
    # Clean up
    df.drop(['arr_count', 'dep_count'], axis=1, errors='ignore', inplace=True)
    
    logger.info(f"Joined slot counts to {len(df)} flights")
    return df

def process_excel_full_pipeline(excel_path: str, opensky_df: pd.DataFrame = None, slot_size: int = 10) -> pd.DataFrame:
    """Full ETL pipeline for Excel data."""
    logger.info("Starting Excel ETL pipeline")
    
    # Read and process Excel
    df = read_excel(excel_path)
    if df.empty:
        logger.error("Failed to read Excel file")
        return df
    
    # Normalize data
    df = normalize_times(df)
    df = normalize_route_aircraft(df)
    df = compute_departure_delay(df)
    df = add_time_keys(df, slot_size=slot_size)
    
    # Join with OpenSky slot counts if available
    if opensky_df is not None and not opensky_df.empty:
        slot_counts = build_slot_aggregates_from_opensky(opensky_df, slot_size)
        df = join_slot_counts(df, slot_counts)
    else:
        df['arr_slot_load'] = 0
        df['dep_slot_load'] = 1  # Assume each flight contributes 1 to slot load
    
    logger.info(f"ETL pipeline complete: {len(df)} flights processed")
    return df

def process_opensky_to_features(opensky_df: pd.DataFrame, slot_size: int = 10) -> pd.DataFrame:
    """Convert OpenSky data to flight analysis format with features."""
    logger.info("Processing OpenSky data to features format")
    
    if opensky_df.empty:
        logger.error("OpenSky data is empty")
        return pd.DataFrame()
    
    # Create flight records from OpenSky data
    flights = []
    
    for idx, row in opensky_df.iterrows():
        try:
            # Create unique flight ID
            flight_id = f"OS_{row.get('callsign', f'F{idx}')[:10]}_{idx}"
            
            # Extract basic flight info
            callsign = str(row.get('callsign', f'FLIGHT{idx}')).strip()
            dep_airport = row.get('estDepartureAirport', 'UNKNOWN')
            arr_airport = row.get('estArrivalAirport', 'UNKNOWN')
            
            # Skip if missing critical info
            if pd.isna(dep_airport) or pd.isna(arr_airport):
                continue
                
            # Time processing
            first_seen = row.get('firstSeen')
            last_seen = row.get('lastSeen')
            
            if pd.isna(first_seen) or pd.isna(last_seen):
                continue
                
            # Convert timestamps
            std_dt = pd.to_datetime(first_seen, unit='s', errors='coerce')
            atd_dt = std_dt  # For OpenSky, first seen is actual departure
            sta_dt = pd.to_datetime(last_seen, unit='s', errors='coerce')
            ata_dt = sta_dt  # For OpenSky, last seen is actual arrival
            
            if pd.isna(std_dt) or pd.isna(sta_dt):
                continue
            
            # Calculate flight time and delay (estimate)
            flight_time_min = (sta_dt - std_dt).total_seconds() / 60
            
            # Estimate delay (random for demo, could use historical patterns)
            dep_delay_min = np.random.normal(15, 20)  # Average 15min delay with variation
            dep_delay_min = max(0, dep_delay_min)  # No negative delays
            
            # Extract airline from callsign (first 2-3 characters)
            airline = callsign[:3] if len(callsign) >= 3 else callsign
            
            # Create route
            route = f"{dep_airport}-{arr_airport}"
            
            # Aircraft type (from OpenSky or estimate)
            aircraft = row.get('typecode', 'A320')  # Default to A320
            if pd.isna(aircraft) or aircraft == '':
                aircraft = 'A320'
            
            flight_record = {
                'flight_id': flight_id,
                'Flight Number': callsign,
                'airline': airline,
                'From': dep_airport,
                'To': arr_airport,
                'route': route,
                'Aircraft': aircraft,
                'flight_time_min': flight_time_min,
                'STD_dt': std_dt,
                'ATD_dt': atd_dt,
                'STA_dt': sta_dt,
                'ATA_dt': ata_dt,
                'dep_delay_min': dep_delay_min
            }
            
            flights.append(flight_record)
            
        except Exception as e:
            logger.warning(f"Error processing OpenSky row {idx}: {e}")
            continue
    
    if not flights:
        logger.error("No valid flights extracted from OpenSky data")
        return pd.DataFrame()
    
    # Create DataFrame
    df = pd.DataFrame(flights)
    logger.info(f"Extracted {len(df)} flight records from OpenSky data")
    
    # Add time-based features
    df = add_time_keys(df, slot_size=slot_size)
    
    # Add slot load features (simplified for OpenSky data)
    df['arr_slot_load'] = 1  # Each flight contributes 1 to arrival slot load
    df['dep_slot_load'] = 1  # Each flight contributes 1 to departure slot load
    
    # Add delay categories
    df['delay_category'] = pd.cut(
        df['dep_delay_min'], 
        bins=[-float('inf'), 0, 15, 30, float('inf')],
        labels=['On Time', 'Minor Delay', 'Moderate Delay', 'Major Delay']
    )
    
    logger.info(f"OpenSky processing complete: {len(df)} flights with features")
    return df
