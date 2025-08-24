"""
Flight Scheduling Decision Assist - CLI Utility
==============================================

Command-line interface for managing the flight scheduling system.
"""

import click
import os
import sys
import subprocess
import json
import numpy as np
from datetime import datetime
import pandas as pd

# Add core modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.config import Config
from core.etl import process_excel_full_pipeline
from core.features import (add_frequency_features, add_time_based_features, 
                          add_load_features, create_delay_labels, assemble_feature_matrix)
from core.model import train_and_eval, save_artifacts, load_artifacts, time_split
from core.opensky import backfill_week, fetch_and_cache_opensky_data
from utils.generate_sample_data import create_sample_excel, create_historical_training_data

@click.group()
def cli():
    """Flight Scheduling Decision Assist CLI"""
    # Validate configuration on startup
    if not Config.validate_config():
        click.echo("⚠️ Configuration issues detected - some features may not work properly")
    else:
        click.echo("✅ Configuration validated successfully")

@cli.command()
@click.option('--force', is_flag=True, help='Force regeneration of existing data')
def setup(force):
    """Initial setup - create directories and sample data"""
    click.echo("🚀 Setting up Flight Scheduling Decision Assist...")
    
    # Create directories
    directories = [
        'data/raw',
        'data/processed', 
        'models',
        'reports',
        'utils'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        click.echo(f"✅ Created directory: {directory}")
    
    # Generate sample data if not exists or force using config paths
    paths = Config.get_data_paths()
    excel_path = paths['raw'] / 'Flight_Data.xlsx'
    historical_path = paths['raw'] / 'Historical_Flight_Data.csv'
    
    if not excel_path.exists() or force:
        click.echo("📊 Generating sample Excel data...")
        create_sample_excel()
        
    if not historical_path.exists() or force:
        click.echo("📈 Generating historical training data...")
        create_historical_training_data()
    
    click.echo("✅ Setup complete!")

@cli.command()
@click.option('--days', default=7, help='Number of days to fetch')
@click.option('--airports', default=None, help='Comma-separated airport codes')
def ingest(days, airports):
    """Ingest data from OpenSky API"""
    if airports is None:
        airports = Config.DEFAULT_AIRPORTS
    else:
        airports = airports.split(',')
    
    click.echo(f"📡 Ingesting {days} days of OpenSky data for {', '.join(airports)}...")
    
    try:
        # Use backfill_week function to get OpenSky data
        data = backfill_week(airports, days=days)
        
        if not data.empty:
            # Save to raw data using config path
            paths = Config.get_data_paths()
            output_path = paths['raw'] / f'opensky_data_{datetime.now().strftime("%Y%m%d")}.csv'
            data.to_csv(output_path, index=False)
            click.echo(f"✅ OpenSky data saved: {output_path}")
            click.echo(f"📊 Fetched {len(data)} flight records")
        else:
            click.echo("⚠️ No data retrieved from OpenSky API")
            
    except Exception as e:
        click.echo(f"❌ Error ingesting data: {str(e)}")

@cli.command()
@click.option('--input-file', default='data/raw/Flight_Data.xlsx', help='Input Excel file path')
@click.option('--output-dir', default='data/processed', help='Output directory')
def process(input_file, output_dir):
    """Process flight data through ETL pipeline"""
    click.echo("⚙️ Processing flight data...")
    
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Process Excel data
        if os.path.exists(input_file):
            click.echo(f"📄 Processing Excel file: {input_file}")
            
            # Load OpenSky data if available
            opensky_data = None
            opensky_files = [f for f in os.listdir('data/raw') if f.startswith('opensky_data_')]
            if opensky_files:
                latest_opensky = os.path.join('data/raw', opensky_files[-1])
                click.echo(f"📡 Loading OpenSky data: {latest_opensky}")
                opensky_data = pd.read_csv(latest_opensky)
            
            # Process using ETL pipeline
            processed_data = process_excel_full_pipeline(input_file, opensky_data)
            
            # Save processed data
            excel_output = os.path.join(output_dir, 'processed_flight_data.csv')
            processed_data.to_csv(excel_output, index=False)
            click.echo(f"✅ Flight data processed: {excel_output}")
            click.echo(f"📊 Processed {len(processed_data)} flights")
        else:
            click.echo(f"❌ Input file not found: {input_file}")
            return
        
        click.echo("✅ Data processing complete!")
        
    except Exception as e:
        click.echo(f"❌ Error processing data: {str(e)}")

@cli.command()
@click.option('--data-dir', default='data/processed', help='Processed data directory')
def features(data_dir):
    """Generate features for ML models"""
    click.echo("🔧 Generating features...")
    
    try:
        # Find processed data files
        data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
        
        if not data_files:
            click.echo("❌ No processed data files found. Run 'process' command first.")
            return
        
        # Load the main processed data file
        main_file = os.path.join(data_dir, 'processed_flight_data.csv')
        if not os.path.exists(main_file):
            # Fall back to first available file
            main_file = os.path.join(data_dir, data_files[0])
        
        click.echo(f"📊 Loading data from: {main_file}")
        data = pd.read_csv(main_file)
        
        # Apply feature engineering pipeline
        click.echo("🔧 Adding frequency features...")
        data = add_frequency_features(data)
        
        click.echo("🔧 Adding time-based features...")
        data = add_time_based_features(data)
        
        click.echo("🔧 Adding load features...")
        data = add_load_features(data)
        
        click.echo("🔧 Creating delay labels...")
        data = create_delay_labels(data)
        
        click.echo("🔧 Assembling feature matrix...")
        X, y_cls, y_reg, feature_info = assemble_feature_matrix(data)
        
        # Save feature matrix and targets
        features_output = os.path.join(data_dir, 'feature_matrix.csv')
        X.to_csv(features_output, index=False)
        
        targets_output = os.path.join(data_dir, 'targets.csv')
        targets_df = pd.DataFrame({
            'y_classification': y_cls,
            'y_regression': y_reg
        })
        targets_df.to_csv(targets_output, index=False)
        
        # Save feature info
        feature_info_output = os.path.join(data_dir, 'feature_info.json')
        import json
        with open(feature_info_output, 'w') as f:
            json.dump(feature_info, f, indent=2)
        
        click.echo(f"✅ Features generated: {features_output}")
        click.echo(f"🎯 Targets saved: {targets_output}")
        click.echo(f"📊 Feature matrix shape: {X.shape}")
        click.echo(f"📝 Feature info: {feature_info_output}")
        
    except Exception as e:
        click.echo(f"❌ Error generating features: {str(e)}")
        import traceback
        click.echo(traceback.format_exc())

@cli.command()
@click.option('--features-file', default='data/processed/feature_matrix.csv', help='Features file path')
@click.option('--targets-file', default='data/processed/targets.csv', help='Targets file path')
@click.option('--model-dir', default='models', help='Model output directory')
def train(features_file, targets_file, model_dir):
    """Train ML models"""
    click.echo("🤖 Training ML models...")
    
    try:
        if not os.path.exists(features_file):
            click.echo("❌ Features file not found. Run 'features' command first.")
            return
            
        if not os.path.exists(targets_file):
            click.echo("❌ Targets file not found. Run 'features' command first.")
            return
        
        # Load features and targets
        click.echo(f"📊 Loading features from: {features_file}")
        X = pd.read_csv(features_file)
        
        click.echo(f"🎯 Loading targets from: {targets_file}")
        targets_df = pd.read_csv(targets_file)
        y_cls = targets_df['y_classification']
        y_reg = targets_df['y_regression']
        
        click.echo(f"📊 Loaded {len(X)} samples for training")
        click.echo(f"📈 Features: {X.shape[1]} columns")
        
        # Create output directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Load feature info to get column types
        feature_info_file = os.path.join(os.path.dirname(features_file), 'feature_info.json')
        if os.path.exists(feature_info_file):
            with open(feature_info_file, 'r') as f:
                feature_info = json.load(f)
                num_cols = feature_info.get('num_cols', feature_info.get('numeric_features', []))
                cat_cols = feature_info.get('cat_cols', feature_info.get('categorical_features', []))
        else:
            # Fallback: detect column types from data
            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
            click.echo("⚠️ Feature info not found, detecting column types automatically")
        
        click.echo(f"🔢 Numeric features: {len(num_cols)}")
        click.echo(f"� Categorical features: {len(cat_cols)}")
        
        # Create time-based train/test split
        # We need the original data with time column for splitting
        processed_data_file = os.path.join(os.path.dirname(features_file), 'processed_flight_data.csv')
        if os.path.exists(processed_data_file):
            click.echo("⏰ Creating time-based train/test split...")
            time_data = pd.read_csv(processed_data_file)
            # Convert STD_dt to datetime for time-based splitting
            time_data['STD_dt'] = pd.to_datetime(time_data['STD_dt'])
            train_idx, test_idx = time_split(time_data, time_col='STD_dt')
        else:
            # Fallback to random split
            click.echo("⚠️ Using random train/test split...")
            from sklearn.model_selection import train_test_split
            train_idx, test_idx = train_test_split(X.index, test_size=0.2, random_state=42)
        
        click.echo(f"📊 Training samples: {len(train_idx)}")
        click.echo(f"📊 Test samples: {len(test_idx)}")
        
        # Train models using the train_and_eval function
        click.echo("🚀 Training classification and regression models...")
        result = train_and_eval(X, y_cls, y_reg, train_idx, test_idx, num_cols, cat_cols)
        
        # Extract models and metrics from result
        classifier = result['models']['classifier']
        regressor = result['models']['regressor']
        metrics = result['metrics']
        
        # Save models and metrics
        click.echo("💾 Saving models and metrics...")
        save_artifacts(classifier, regressor, metrics, model_dir)
        
        click.echo("✅ Models trained successfully!")
        click.echo("📈 Model Performance:")
        
        # Display metrics
        for model_type, model_metrics in metrics.items():
            click.echo(f"\n🎯 {model_type.upper()}:")
            for metric_name, metric_value in model_metrics.items():
                if isinstance(metric_value, float):
                    click.echo(f"  - {metric_name}: {metric_value:.4f}")
                else:
                    click.echo(f"  - {metric_name}: {metric_value}")
        
        click.echo(f"\n💾 Models saved in: {model_dir}")
        
    except Exception as e:
        click.echo(f"❌ Error training models: {str(e)}")
        import traceback
        click.echo(traceback.format_exc())

@cli.command()
@click.option('--host', default='localhost', help='Host address')
@click.option('--port', default=8501, help='Port number')
def run(host, port):
    """Launch Streamlit application"""
    click.echo("🌐 Launching Streamlit application...")
    
    try:
        app_path = os.path.join('app', 'main.py')
        if not os.path.exists(app_path):
            click.echo("❌ Streamlit app not found. Check app/main.py")
            return
        
        cmd = [
            'streamlit', 'run', app_path,
            '--server.address', host,
            '--server.port', str(port),
            '--theme.base', 'light'
        ]
        
        click.echo(f"🚀 Starting app at http://{host}:{port}")
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        click.echo("\n👋 Application stopped by user")
    except Exception as e:
        click.echo(f"❌ Error running app: {str(e)}")

@cli.command()
@click.option('--data-dir', default='data/processed', help='Data directory to analyze')
def status(data_dir):
    """Show system status and data summary"""
    click.echo("📊 Flight Scheduling System Status")
    click.echo("=" * 40)
    
    # Check directories
    directories = ['data/raw', 'data/processed', 'models', 'reports']
    for directory in directories:
        status_icon = "✅" if os.path.exists(directory) else "❌"
        click.echo(f"{status_icon} {directory}")
    
    click.echo("\n📄 Data Files:")
    
    # Raw data
    raw_files = []
    if os.path.exists('data/raw'):
        raw_files = os.listdir('data/raw')
    
    for file in raw_files:
        file_path = os.path.join('data/raw', file)
        size = os.path.getsize(file_path) / 1024 / 1024  # MB
        click.echo(f"  📁 {file} ({size:.1f} MB)")
    
    # Processed data
    processed_files = []
    if os.path.exists(data_dir):
        processed_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    click.echo(f"\n🔧 Processed Files: {len(processed_files)}")
    for file in processed_files:
        file_path = os.path.join(data_dir, file)
        if os.path.exists(file_path):
            data = pd.read_csv(file_path)
            click.echo(f"  📊 {file}: {len(data)} records")
    
    # Models
    model_files = []
    if os.path.exists('models'):
        model_files = [f for f in os.listdir('models') if f.endswith('.pkl')]
    
    click.echo(f"\n🤖 Trained Models: {len(model_files)}")
    for file in model_files:
        click.echo(f"  🎯 {file}")

@cli.command()
def clean():
    """Clean temporary files and caches"""
    click.echo("🧹 Cleaning temporary files...")
    
    # Patterns to clean
    patterns = [
        '__pycache__',
        '*.pyc',
        '.pytest_cache',
        'reports/*.tmp'
    ]
    
    import glob
    import shutil
    
    cleaned = 0
    for pattern in patterns:
        for item in glob.glob(pattern, recursive=True):
            try:
                if os.path.isdir(item):
                    shutil.rmtree(item)
                else:
                    os.remove(item)
                cleaned += 1
                click.echo(f"🗑️ Removed: {item}")
            except Exception as e:
                click.echo(f"⚠️ Could not remove {item}: {str(e)}")
    
    click.echo(f"✅ Cleaned {cleaned} items")

@cli.command()
def config_status():
    """Show configuration status and validate settings."""
    click.echo("🔧 Configuration Status")
    click.echo("=" * 50)
    
    # Environment variables
    click.echo("\n📋 Environment Variables:")
    click.echo(f"  OpenSky User: {'✅ Set' if Config.OPENSKY_USER else '❌ Not set'}")
    click.echo(f"  OpenSky Pass: {'✅ Set' if Config.OPENSKY_PASS else '❌ Not set'}")
    click.echo(f"  OpenAI API Key: {'✅ Set' if Config.OPENAI_API_KEY else '❌ Not set'}")
    
    # Application settings
    click.echo("\n⚙️ Application Settings:")
    click.echo(f"  App Name: {Config.APP_NAME}")
    click.echo(f"  Version: {Config.APP_VERSION}")
    click.echo(f"  Debug Mode: {Config.DEBUG}")
    click.echo(f"  Default Airports: {', '.join(Config.DEFAULT_AIRPORTS)}")
    click.echo(f"  Default Slot Size: {Config.DEFAULT_SLOT_SIZE} minutes")
    click.echo(f"  Default Capacity: {Config.DEFAULT_CAPACITY_PER_SLOT} per slot")
    
    # API settings
    click.echo("\n🌐 API Settings:")
    click.echo(f"  OpenSky Base URL: {Config.OPENSKY_BASE_URL}")
    click.echo(f"  OpenAI Model: {Config.OPENAI_MODEL}")
    click.echo(f"  Retry Attempts: {Config.API_RETRY_ATTEMPTS}")
    click.echo(f"  Retry Delay: {Config.API_RETRY_DELAY}s")
    
    # Directory paths
    click.echo("\n📁 Directory Paths:")
    paths = Config.get_data_paths()
    for name, path in paths.items():
        exists = "✅" if path.exists() else "❌"
        click.echo(f"  {name.title()}: {exists} {path}")
    
    # Validation
    click.echo("\n🔍 Validation:")
    is_valid = Config.validate_config()
    if is_valid:
        click.echo("✅ All configuration checks passed!")
    else:
        click.echo("⚠️ Some configuration issues detected")

@cli.command()
def test_opensky():
    """Test OpenSky API connection and credentials."""
    click.echo("🔍 Testing OpenSky API Connection...")
    click.echo("=" * 50)
    
    from core.opensky import check_opensky_api_status, diagnose_opensky_issues
    
    # Run diagnostic
    diagnostic = diagnose_opensky_issues()
    click.echo(diagnostic)
    
    # Detailed status
    status = check_opensky_api_status()
    click.echo("\n📊 Detailed Status:")
    click.echo(f"  API Available: {'✅' if status['api_available'] else '❌'}")
    click.echo(f"  Authentication Valid: {'✅' if status['auth_valid'] else '❌'}")
    click.echo(f"  Can Fetch Flights: {'✅' if status['can_fetch_flights'] else '❌'}")
    
    if status['can_fetch_flights']:
        click.echo("\n🚀 Testing actual data fetch...")
        try:
            from core.opensky import backfill_week
            data = backfill_week(['VABB'], days=1)
            if not data.empty:
                click.echo(f"✅ Successfully fetched {len(data)} flight records!")
            else:
                click.echo("⚠️ API worked but no flight data returned")
        except Exception as e:
            click.echo(f"❌ Data fetch failed: {e}")
    else:
        click.echo("\n💡 Fix the issues above to enable live data fetching")

if __name__ == '__main__':
    cli()
