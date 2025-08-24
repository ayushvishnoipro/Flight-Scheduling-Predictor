"""
Sample Data Generator for Flight Scheduling MVP
==============================================

Generates realistic sample flight data for testing and demo purposes.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_sample_flight_data(num_flights=1000, days=7):
    """Generate sample flight data for testing"""
    
    # Airport and airline configurations
    airports = ['VABB', 'VIDP']  # Mumbai, Delhi
    airlines = ['6E', 'AI', 'SG', 'UK', '9W', 'G8']  # Major Indian carriers
    aircraft_types = ['A320', 'A321', 'B737', 'B738', 'ATR72', 'Q400']
    
    # Generate flight data
    flights = []
    base_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    
    for i in range(num_flights):
        # Random flight details
        airline = random.choice(airlines)
        from_airport = random.choice(airports)
        to_airport = random.choice([a for a in airports if a != from_airport])
        aircraft = random.choice(aircraft_types)
        
        # Random scheduled time (spread across 7 days)
        day_offset = random.randint(0, days-1)
        hour = random.randint(5, 23)  # Flights between 5 AM and 11 PM
        minute = random.choice([0, 15, 30, 45])  # Quarter-hour slots
        
        std = base_date + timedelta(days=day_offset, hours=hour, minutes=minute)
        
        # Generate delay (realistic distribution)
        delay_prob = random.random()
        if delay_prob < 0.7:  # 70% on-time (within 15 min)
            delay = max(0, random.gauss(5, 10))
        elif delay_prob < 0.9:  # 20% moderate delay (15-60 min)
            delay = random.gauss(30, 15)
        else:  # 10% significant delay (>60 min)
            delay = random.gauss(90, 30)
        
        delay = max(0, delay)  # No negative delays
        atd = std + timedelta(minutes=delay)
        
        flight = {
            'flight_id': f"{airline}{1000+i}",
            'airline': airline,
            'From': from_airport,
            'To': to_airport,
            'route': f"{from_airport}-{to_airport}",
            'Aircraft': aircraft,
            'STD': std.strftime('%Y-%m-%d %H:%M:%S'),
            'ATD': atd.strftime('%Y-%m-%d %H:%M:%S'),
            'Pax': random.randint(50, 180),  # Passenger count
            'Cargo': random.randint(1000, 5000),  # Cargo in kg
        }
        
        flights.append(flight)
    
    return pd.DataFrame(flights)

def generate_historical_data(months=3):
    """Generate historical data for training"""
    
    # Generate 3 months of historical data
    total_flights = months * 30 * 200  # ~200 flights per day
    
    flights = []
    base_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=months*30)
    
    airports = ['VABB', 'VIDP']
    airlines = ['6E', 'AI', 'SG', 'UK', '9W', 'G8']
    aircraft_types = ['A320', 'A321', 'B737', 'B738', 'ATR72', 'Q400']
    
    for i in range(total_flights):
        # Seasonal and daily patterns
        day_of_year = (base_date + timedelta(days=i//200)).timetuple().tm_yday
        hour = random.randint(5, 23)
        
        # Weather impact (monsoon season delays)
        weather_factor = 1.0
        if 150 < day_of_year < 270:  # Monsoon season
            weather_factor = 1.5
        
        # Hour-based congestion
        congestion_factor = 1.0
        if 6 <= hour <= 10 or 18 <= hour <= 22:  # Peak hours
            congestion_factor = 1.3
        
        airline = random.choice(airlines)
        from_airport = random.choice(airports)
        to_airport = random.choice([a for a in airports if a != from_airport])
        aircraft = random.choice(aircraft_types)
        
        # Scheduled time
        day_offset = i // 200
        minute = random.choice([0, 15, 30, 45])
        std = base_date + timedelta(days=day_offset, hours=hour, minutes=minute)
        
        # Realistic delay modeling
        base_delay = random.gauss(10, 20) * weather_factor * congestion_factor
        
        # Airline-specific factors
        airline_factors = {'6E': 0.8, 'AI': 1.2, 'SG': 0.9, 'UK': 1.0, '9W': 1.1, 'G8': 0.9}
        base_delay *= airline_factors.get(airline, 1.0)
        
        # Aircraft-specific factors
        aircraft_factors = {'A320': 1.0, 'A321': 1.1, 'B737': 0.9, 'B738': 0.95, 'ATR72': 1.2, 'Q400': 1.15}
        base_delay *= aircraft_factors.get(aircraft, 1.0)
        
        delay = max(0, base_delay)
        atd = std + timedelta(minutes=delay)
        
        flight = {
            'flight_id': f"{airline}{10000+i}",
            'airline': airline,
            'From': from_airport,
            'To': to_airport,
            'route': f"{from_airport}-{to_airport}",
            'Aircraft': aircraft,
            'STD': std.strftime('%Y-%m-%d %H:%M:%S'),
            'ATD': atd.strftime('%Y-%m-%d %H:%M:%S'),
            'Pax': random.randint(50, 180),
            'Cargo': random.randint(1000, 5000),
        }
        
        flights.append(flight)
    
    return pd.DataFrame(flights)

def create_sample_excel():
    """Create sample Excel file matching expected format"""
    
    # Generate recent flight data
    df = generate_sample_flight_data(num_flights=2000, days=7)
    
    # Ensure data directory exists
    os.makedirs('data/raw', exist_ok=True)
    
    # Save to Excel
    excel_path = 'data/raw/Flight_Data.xlsx'
    df.to_excel(excel_path, index=False, sheet_name='Flights')
    
    print(f"Sample Excel file created: {excel_path}")
    print(f"Contains {len(df)} flights over 7 days")
    
    return excel_path

def create_historical_training_data():
    """Create historical data for model training"""
    
    # Generate historical data
    df = generate_historical_data(months=3)
    
    # Ensure data directory exists
    os.makedirs('data/raw', exist_ok=True)
    
    # Save to CSV
    csv_path = 'data/raw/Historical_Flight_Data.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"Historical training data created: {csv_path}")
    print(f"Contains {len(df)} flights over 3 months")
    
    return csv_path

if __name__ == "__main__":
    print("Generating sample flight data...")
    
    # Create sample Excel file
    excel_path = create_sample_excel()
    
    # Create historical data
    csv_path = create_historical_training_data()
    
    print("\nSample data generation complete!")
    print(f"Files created:")
    print(f"  - {excel_path}")
    print(f"  - {csv_path}")
    print("\nYou can now run the ETL pipeline and train models.")
