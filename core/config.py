"""
Configuration module for Flight Predictor application.
Loads environment variables and provides centralized access to configuration.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
project_root = Path(__file__).parent.parent
env_path = project_root / '.env'

if env_path.exists():
    load_dotenv(env_path)
    logger.info(f"Loaded environment variables from {env_path}")
else:
    logger.warning(f"No .env file found at {env_path}")

class Config:
    """Centralized configuration class."""
    
    # OpenSky API Configuration
    OPENSKY_USER = os.getenv('OPENSKY_USER')
    OPENSKY_PASS = os.getenv('OPENSKY_PASS')
    OPENSKY_BASE_URL = os.getenv('OPENSKY_BASE_URL', 'https://opensky-network.org/api')
    
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
    OPENAI_TEMPERATURE = float(os.getenv('OPENAI_TEMPERATURE', '0.1'))
    
    # Application Configuration
    APP_NAME = os.getenv('APP_NAME', 'Flight Scheduling Decision Assist')
    APP_VERSION = os.getenv('APP_VERSION', '1.0.0')
    DEBUG = os.getenv('DEBUG', 'False').lower() in ('true', '1', 'yes')
    
    # Data Configuration
    DEFAULT_AIRPORTS = os.getenv('DEFAULT_AIRPORTS', 'VABB,VIDP').split(',')
    DEFAULT_SLOT_SIZE = int(os.getenv('DEFAULT_SLOT_SIZE', '10'))
    DEFAULT_CAPACITY_PER_SLOT = int(os.getenv('DEFAULT_CAPACITY_PER_SLOT', '12'))
    
    # API Rate Limiting
    API_RETRY_ATTEMPTS = int(os.getenv('API_RETRY_ATTEMPTS', '3'))
    API_RETRY_DELAY = float(os.getenv('API_RETRY_DELAY', '2.0'))
    API_BACKOFF_FACTOR = float(os.getenv('API_BACKOFF_FACTOR', '2.0'))
    
    # File Paths
    PROJECT_ROOT = project_root
    DATA_DIR = project_root / 'data'
    RAW_DATA_DIR = DATA_DIR / 'raw'
    PROCESSED_DATA_DIR = DATA_DIR / 'processed'
    MODELS_DIR = project_root / 'models'
    REPORTS_DIR = project_root / 'reports'
    
    @classmethod
    def validate_config(cls):
        """Validate that required configuration is present."""
        issues = []
        
        # Check OpenAI API key for chatbot functionality
        if not cls.OPENAI_API_KEY:
            issues.append("OPENAI_API_KEY not set - chatbot functionality will be disabled")
        
        # Check OpenSky credentials for live data
        if not cls.OPENSKY_USER or not cls.OPENSKY_PASS:
            issues.append("OpenSky credentials not set - live data fetching may be limited")
        
        # Create directories if they don't exist
        for directory in [cls.DATA_DIR, cls.RAW_DATA_DIR, cls.PROCESSED_DATA_DIR, 
                         cls.MODELS_DIR, cls.REPORTS_DIR]:
            directory.mkdir(exist_ok=True, parents=True)
        
        if issues:
            for issue in issues:
                logger.warning(f"Configuration issue: {issue}")
        
        return len(issues) == 0
    
    @classmethod
    def get_opensky_auth(cls):
        """Get OpenSky API authentication tuple."""
        if cls.OPENSKY_USER and cls.OPENSKY_PASS:
            return (cls.OPENSKY_USER, cls.OPENSKY_PASS)
        return None
    
    @classmethod
    def get_openai_config(cls):
        """Get OpenAI configuration."""
        return {
            'api_key': cls.OPENAI_API_KEY,
            'model': cls.OPENAI_MODEL,
            'temperature': cls.OPENAI_TEMPERATURE
        }
    
    @classmethod
    def get_data_paths(cls):
        """Get data directory paths."""
        return {
            'project_root': cls.PROJECT_ROOT,
            'data': cls.DATA_DIR,
            'raw': cls.RAW_DATA_DIR,
            'processed': cls.PROCESSED_DATA_DIR,
            'models': cls.MODELS_DIR,
            'reports': cls.REPORTS_DIR
        }

# Initialize and validate configuration on import
config_valid = Config.validate_config()

if config_valid:
    logger.info("Configuration loaded and validated successfully")
else:
    logger.warning("Configuration loaded with issues - some features may not work")
