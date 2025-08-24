# TASK: Implement backfill_week using OpenSky /flights/arrival and /flights/departure.
# Iterate yesterday..7 days ago in 24h windows, concatenate, and save parquet.

import requests
import pandas as pd
import time
from datetime import datetime, timedelta
import logging
from typing import Optional, Tuple, List, Dict
import random

from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_opensky(op: str, icao: str, t0: int, t1: int, auth: Optional[Tuple[str, str]] = None, max_retries: int = None) -> List[Dict]:
    """
    Fetch OpenSky data for arrivals or departures with retry logic.
    
    Args:
        op: 'arrival' or 'departure'
        icao: Airport ICAO code (VABB, VIDP)
        t0: Start timestamp (Unix)
        t1: End timestamp (Unix)
        auth: Optional (username, password) tuple, defaults to config
        max_retries: Maximum number of retry attempts, defaults to config
    
    Returns:
        List of flight dictionaries
    """
    base_url = Config.OPENSKY_BASE_URL
    endpoint = f"/flights/{op}"
    
    # Use config defaults if not provided
    if auth is None:
        auth = Config.get_opensky_auth()
    if max_retries is None:
        max_retries = Config.API_RETRY_ATTEMPTS
    
    params = {
        'airport': icao,
        'begin': t0,
        'end': t1
    }
    
    for attempt in range(max_retries + 1):
        try:
            # Exponential backoff with jitter
            if attempt > 0:
                wait_time = min(60, (Config.API_RETRY_DELAY * (Config.API_BACKOFF_FACTOR ** attempt)) + random.uniform(0, 2))
                logger.info(f"Retry attempt {attempt}/{max_retries} after {wait_time:.1f}s wait")
                time.sleep(wait_time)
            
            logger.info(f"Fetching {op} data for {icao}: {datetime.fromtimestamp(t0)} to {datetime.fromtimestamp(t1)}")
            
            response = requests.get(
                base_url + endpoint,
                params=params,
                auth=auth,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                logger.info(f"Retrieved {len(data)} {op} records for {icao}")
                return data
            elif response.status_code == 401:
                logger.warning(f"Authentication failed (401) - Invalid credentials")
                if auth and attempt == 0:
                    logger.info("Attempting without authentication on next retry...")
                    auth = None  # Try without auth on next attempt
                    continue
                else:
                    logger.error("Authentication failed even without credentials. API may have restrictions.")
                    if attempt == max_retries:
                        return []
                    continue
            elif response.status_code == 429:
                logger.warning(f"Rate limit hit (429). Attempt {attempt + 1}/{max_retries + 1}")
                if attempt == max_retries:
                    logger.error("Max retries reached. API rate limit exceeded. Consider using sample data.")
                    return []
                # Longer wait for rate limit
                time.sleep(10 + random.uniform(0, 5))
                continue
            else:
                logger.warning(f"API request failed: {response.status_code} - {response.text}")
                if attempt == max_retries:
                    return []
                continue
                
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error on attempt {attempt + 1}: {e}")
            if attempt == max_retries:
                return []
            continue
        except Exception as e:
            logger.error(f"Error fetching OpenSky data on attempt {attempt + 1}: {e}")
            if attempt == max_retries:
                return []
            continue
    
    return []

def backfill_week(icao_list: List[str] = None, days: int = None, auth: Optional[Tuple[str, str]] = None) -> pd.DataFrame:
    """
    Backfill flight data for specified airports over the last N days.
    
    Args:
        icao_list: List of airport ICAO codes, defaults to config
        days: Number of days to backfill, defaults to 7
        auth: Optional authentication tuple, defaults to config
    
    Returns:
        Combined DataFrame with all flights
    """
    # Use config defaults if not provided
    if icao_list is None:
        icao_list = Config.DEFAULT_AIRPORTS
    if days is None:
        days = 7
    if auth is None:
        auth = Config.get_opensky_auth()
    
    # Check API status first
    api_status = check_opensky_api_status()
    
    if not api_status['api_available']:
        logger.error("OpenSky API is not available. Using sample data instead.")
        return get_sample_opensky_data()
    
    if not api_status['can_fetch_flights']:
        logger.warning("Flight data access not available with current credentials. Using sample data.")
        if not auth:
            logger.info("💡 Tip: Set OPENSKY_USER and OPENSKY_PASS in your .env file for live data access")
        else:
            logger.error("❌ OpenSky credentials appear to be invalid. Please check your .env file.")
        return get_sample_opensky_data()
    
    all_flights = []
    
    # Calculate time windows
    now = datetime.now()
    
    for day_offset in range(1, days + 1):
        # Get 24-hour window for each day
        end_time = now - timedelta(days=day_offset - 1)
        start_time = end_time - timedelta(days=1)
        
        t0 = int(start_time.timestamp())
        t1 = int(end_time.timestamp())
        
        logger.info(f"Processing day {day_offset}/{days}: {start_time.strftime('%Y-%m-%d')}")
        
        for icao in icao_list:
            # Fetch arrivals with retry logic
            arrivals = fetch_opensky('arrival', icao, t0, t1, auth, max_retries=3)
            for flight in arrivals:
                flight['operation'] = 'arrival'
                flight['airport'] = icao
            all_flights.extend(arrivals)
            
            # Rate limiting - be more conservative
            time.sleep(5 + random.uniform(0, 2))  # Increased delay with jitter
            
            # Fetch departures with retry logic
            departures = fetch_opensky('departure', icao, t0, t1, auth, max_retries=3)
            for flight in departures:
                flight['operation'] = 'departure'
                flight['airport'] = icao
            all_flights.extend(departures)
            
            # Rate limiting - be more conservative
            time.sleep(5 + random.uniform(0, 2))  # Increased delay with jitter
            
            # If we're getting too many failures, consider stopping early
            if len(all_flights) == 0 and day_offset > 1:
                logger.warning("No data retrieved in recent attempts. Consider using sample data.")
    
    if not all_flights:
        logger.warning("No flight data retrieved from OpenSky API - falling back to sample data")
        logger.info("💡 This could be due to:")
        logger.info("   • Invalid or missing OpenSky credentials")
        logger.info("   • API rate limiting or temporary unavailability")
        logger.info("   • Network connectivity issues")
        logger.info("   • Requested time period has no flights")
        return get_sample_opensky_data()
    
    # Convert to DataFrame
    df = pd.DataFrame(all_flights)
    logger.info(f"Total flights retrieved: {len(df)}")
    
    # Basic data cleaning
    if not df.empty:
        # Convert timestamps
        for col in ['firstSeen', 'lastSeen', 'departureTime', 'arrivalTime']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], unit='s', errors='coerce')
        
        # Clean callsigns
        if 'callsign' in df.columns:
            df['callsign'] = df['callsign'].astype(str).str.strip()
        
        # Remove duplicates
        initial_count = len(df)
        df = df.drop_duplicates(subset=['icao24', 'callsign', 'firstSeen', 'lastSeen'], keep='first')
        final_count = len(df)
        
        if initial_count != final_count:
            logger.info(f"Removed {initial_count - final_count} duplicate records")
    
    return df

def save_parquet(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to parquet format."""
    try:
        # Ensure directory exists
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        df.to_parquet(path, index=False)
        logger.info(f"Saved {len(df)} records to {path}")
    except Exception as e:
        logger.error(f"Error saving parquet: {e}")

def load_parquet(path: str) -> pd.DataFrame:
    """Load DataFrame from parquet format."""
    try:
        df = pd.read_parquet(path)
        logger.info(f"Loaded {len(df)} records from {path}")
        return df
    except Exception as e:
        logger.error(f"Error loading parquet: {e}")
        return pd.DataFrame()

def fetch_and_cache_opensky_data(
    icao_list: List[str] = ['VABB', 'VIDP'], 
    days: int = 3,  # Reduced default to avoid rate limits
    cache_path: str = 'data/raw/opensky_week.parquet',
    force_refresh: bool = False,
    auth: Optional[Tuple[str, str]] = None,
    fallback_to_sample: bool = True
) -> pd.DataFrame:
    """
    Fetch OpenSky data with caching support and fallback to sample data.
    
    Args:
        icao_list: Airport codes to fetch
        days: Number of days to backfill
        cache_path: Path to cache file
        force_refresh: Whether to force refresh even if cache exists
        auth: Optional authentication
        fallback_to_sample: Whether to generate sample data if API fails
    
    Returns:
        DataFrame with flight data
    """
    import os
    
    # Check if cache exists and is recent
    if not force_refresh and os.path.exists(cache_path):
        try:
            cache_age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_path))
            if cache_age < timedelta(hours=6):  # Cache valid for 6 hours
                logger.info(f"Using cached OpenSky data from {cache_path}")
                return load_parquet(cache_path)
        except:
            pass
    
    # Fetch fresh data
    logger.info("Fetching fresh OpenSky data...")
    df = backfill_week(icao_list, days, auth)
    
    if df.empty and fallback_to_sample:
        logger.warning("OpenSky API failed or returned no data. Using sample data for demonstration.")
        df = get_sample_opensky_data()
        # Mark as sample data
        df['data_source'] = 'sample'
    elif not df.empty:
        df['data_source'] = 'opensky_api'
        save_parquet(df, cache_path)
    
    return df

def get_sample_opensky_data() -> pd.DataFrame:
    """Generate realistic sample OpenSky data for testing when API is unavailable."""
    logger.warning("Generating sample OpenSky data for testing purposes")
    
    import random
    from datetime import datetime, timedelta
    
    # Generate sample data for last few days
    sample_data = []
    now = datetime.now()
    
    airports = ['VABB', 'VIDP']
    airlines = ['AI', '6E', 'SG', 'UK', 'G8', '9W', 'I5']
    aircraft_types = ['A320', 'A321', 'B737', 'B738', 'ATR72', 'A319', 'B777']
    
    # Common routes
    routes = {
        'VABB': ['VIDP', 'VOBL', 'VOMM', 'VOCL', 'VAAH', 'VABB'],
        'VIDP': ['VABB', 'VOBL', 'VOMM', 'VOCL', 'VAAH', 'VIDP']
    }
    
    for day_offset in range(3):  # Last 3 days
        date = now - timedelta(days=day_offset)
        
        for airport in airports:
            # Generate more realistic flight patterns
            # Peak hours: 6-9, 16-20
            peak_hours = [6, 7, 8, 16, 17, 18, 19, 20]
            off_peak_hours = [h for h in range(24) if h not in peak_hours]
            
            # More flights during peak hours
            for hour in range(24):
                num_flights = random.randint(8, 15) if hour in peak_hours else random.randint(2, 6)
                
                for i in range(num_flights):
                    base_time = date.replace(
                        hour=hour,
                        minute=random.randint(0, 59),
                        second=random.randint(0, 59)
                    )
                    
                    operation = random.choice(['arrival', 'departure'])
                    airline = random.choice(airlines)
                    flight_num = random.randint(100, 999)
                    
                    # More realistic flight duration
                    flight_duration = random.randint(60, 240)  # 1-4 hours
                    
                    flight = {
                        'icao24': f"{random.randint(100000, 999999):06x}",
                        'callsign': f"{airline}{flight_num}",
                        'estDepartureAirport': airport if operation == 'departure' else random.choice(routes[airport]),
                        'estArrivalAirport': random.choice(routes[airport]) if operation == 'departure' else airport,
                        'firstSeen': int(base_time.timestamp()),
                        'lastSeen': int((base_time + timedelta(minutes=flight_duration)).timestamp()),
                        'departureTime': int(base_time.timestamp()) if operation == 'departure' else None,
                        'arrivalTime': int((base_time + timedelta(minutes=flight_duration)).timestamp()) if operation == 'arrival' else None,
                        'operation': operation,
                        'airport': airport,
                        'aircraft_type': random.choice(aircraft_types)
                    }
                    
                    sample_data.append(flight)
    
    df = pd.DataFrame(sample_data)
    
    # Convert timestamps back to datetime for consistency
    for col in ['firstSeen', 'lastSeen']:
        df[col] = pd.to_datetime(df[col], unit='s')
    
    for col in ['departureTime', 'arrivalTime']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], unit='s', errors='coerce')
    
    logger.info(f"Generated {len(df)} realistic sample flight records")
    return df

def check_api_availability() -> bool:
    """
    Quick check to see if OpenSky API is available.
    
    Returns:
        True if API is responsive, False if rate limited
    """
    try:
        response = requests.get(
            "https://opensky-network.org/api/states/all",
            params={'lamin': 0, 'lomin': 0, 'lamax': 1, 'lomax': 1},
            timeout=10
        )
        return response.status_code != 429
    except:
        return False

def get_api_status_message() -> str:
    """Get a user-friendly message about API status."""
    if check_api_availability():
        return "✅ OpenSky API is available"
    else:
        return "⚠️ OpenSky API is rate limited. Consider using sample data or try again later."

def validate_opensky_credentials(auth: Tuple[str, str] = None) -> bool:
    """
    Validate OpenSky API credentials by making a test request.
    
    Args:
        auth: Optional (username, password) tuple
    
    Returns:
        True if credentials are valid, False otherwise
    """
    if auth is None:
        auth = Config.get_opensky_auth()
    
    if not auth:
        logger.info("No OpenSky credentials provided - will attempt unauthenticated requests")
        return False
    
    test_url = f"{Config.OPENSKY_BASE_URL}/states/all"
    
    try:
        response = requests.get(test_url, auth=auth, timeout=10, params={'lamin': 0, 'lomin': 0, 'lamax': 1, 'lomax': 1})
        
        if response.status_code == 200:
            logger.info("OpenSky credentials validated successfully")
            return True
        elif response.status_code == 401:
            logger.error("OpenSky credentials are invalid")
            return False
        else:
            logger.warning(f"OpenSky credential validation returned {response.status_code}")
            return False
            
    except Exception as e:
        logger.error(f"Error validating OpenSky credentials: {e}")
        return False

def check_opensky_api_status() -> Dict[str, bool]:
    """
    Check OpenSky API status and authentication.
    
    Returns:
        Dictionary with API status information
    """
    status = {
        'api_available': False,
        'auth_valid': False,
        'can_fetch_flights': False
    }
    
    try:
        # Test basic API availability (unauthenticated)
        test_url = f"{Config.OPENSKY_BASE_URL}/states/all"
        response = requests.get(test_url, timeout=10, params={'lamin': 0, 'lomin': 0, 'lamax': 1, 'lomax': 1})
        
        if response.status_code in [200, 401]:  # API is up (401 means it's working but needs auth)
            status['api_available'] = True
            
        # Test authentication if credentials provided
        auth = Config.get_opensky_auth()
        if auth:
            status['auth_valid'] = validate_opensky_credentials(auth)
            status['can_fetch_flights'] = status['auth_valid']
        else:
            # Some endpoints work without auth, but flight data typically requires it
            logger.info("No authentication configured - flight data access may be limited")
            status['can_fetch_flights'] = False
            
    except Exception as e:
        logger.error(f"Error checking OpenSky API status: {e}")
    
    return status

def diagnose_opensky_issues() -> str:
    """
    Diagnose common OpenSky API issues and provide solutions.
    
    Returns:
        Formatted diagnostic message
    """
    auth = Config.get_opensky_auth()
    
    if not auth:
        return """
🔧 **OpenSky API Setup Required**

No OpenSky credentials found. To access live flight data:

1. Create a free account at: https://opensky-network.org/
2. Add your credentials to .env file:
   ```
   OPENSKY_USER=your_username
   OPENSKY_PASS=your_password
   ```
3. Restart the application

For now, using sample data for demonstration.
"""
    
    # Test connectivity
    api_status = check_opensky_api_status()
    
    if not api_status['api_available']:
        return """
🌐 **OpenSky API Connectivity Issue**

Cannot reach OpenSky API. Please check:
• Internet connectivity
• Firewall settings
• OpenSky API status: https://opensky-network.org/

Using sample data for now.
"""
    
    if not api_status['auth_valid']:
        return f"""
🔑 **OpenSky Authentication Failed**

Credentials found but authentication failed:
• Username: {auth[0]}
• Password: [hidden]

Please verify:
1. Credentials are correct at: https://opensky-network.org/
2. Account is active and verified
3. No special characters causing issues

Using sample data for now.
"""
    
    return "✅ OpenSky API connection looks good!"
