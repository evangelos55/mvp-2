import os
import logging

# --- Logger Configuration ---
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

def initialize_project_structure():
    """
    Creates the necessary directory tree for the Century Manifold.
    Ensures that raw data and processed analytics are isolated.
    """
    directories = [
        "config/universes",    # Destination for euro_alternative_100.json
        "data/raw",            # Destination for euro_pilot_100.csv
        "data/processed",      # Destination for century_analytics_v3.csv
        "src/data_factory",    # Logic for extraction
        "src/pipelines",       # Logic for the Master Pipeline
        "logs"                 # Traceability for the 5050 parameters
    ]

    logger.info("🚀 Initializing Pipeline Directory Structure...")
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"✅ Created: {directory}")
        else:
            logger.info(f"ℹ️ Directory already exists: {directory}")

def verify_existing_components():
    """
    Checks if your production-ready modules are in the correct place.
    These are the 'brains' of the manifold.
    """
    # These files must be in your root folder for the pipeline to import them
    core_modules = [
        "manifold_geometry.py",
        "signal_analysis.py",
        "indicators.py",
        "spectrale_analysis.py"
    ]
    
    logger.info("🔍 Verifying Core Geometric Modules...")
    missing_files = []
    
    for file in core_modules:
        if os.path.exists(file):
            logger.info(f"✅ Found: {file}")
        else:
            logger.warning(f"⚠️ Missing: {file}. The pipeline will fail without this module.")
            missing_files.append(file)
            
    return len(missing_files) == 0

if __name__ == "__main__":
    # 1. Create Folders
    initialize_project_structure()
    
    # 2. Check Modules
    ready = verify_existing_components()
    
    if ready:
        logger.info("🚀 SYSTEM READY: You can now run the Master Pipeline on euro_pilot_100.csv.")
    else:
        logger.error("❌ SYSTEM INCOMPLETE: Please move your .py modules to the root directory.")