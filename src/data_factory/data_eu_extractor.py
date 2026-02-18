import pandas as pd
import numpy as np
import yfinance as yf
import os
import json
import logging
from datetime import datetime
from tqdm import tqdm

# --- Logger Configuration ---
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s : %(message)s'
)
logger = logging.getLogger(__name__)

def harvest_century_manifold(start_date="2023-01-01"):
    """
    Loads universe from JSON, harvests market data, and archives 
    the result with a timestamp for traceability.
    """
    # 1. PATH RESOLUTION
    # Locating project root from src/data_factory/
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    json_path = os.path.join(base_dir, "config/universes", "euro_alternative_100.json")
    raw_dir = os.path.join(base_dir, "data", "raw")
    
    # Ensure raw data directory exists
    os.makedirs(raw_dir, exist_ok=True)

    # 2. LOAD UNIVERSE FROM JSON
    if not os.path.exists(json_path):
        logger.error(f"❌ JSON Universe file not found at: {json_path}")
        return

    try:
        with open(json_path, 'r') as f:
            config = json.load(f)
        
        # Extracting all tickers across all thematic categories
        tickers_dict = config.get("tickers", {})
        all_tickers = []
        for category, list_of_tickers in tickers_dict.items():
            all_tickers.extend(list_of_tickers)
        
        # Remove potential duplicates
        all_tickers = list(dict.fromkeys(all_tickers))
        logger.info(f"📂 Universe loaded: {len(all_tickers)} unique tickers identified.")
    except Exception as e:
        logger.error(f"❌ Failed to parse JSON: {e}")
        return

    # 3. HARVESTING DATA
    logger.info(f"🚀 Starting extraction for {len(all_tickers)} dimensions...")
    data_store = {}
    failed_tickers = []

    for ticker in tqdm(all_tickers, desc="Harvesting Dimensions"):
        try:
            # auto_adjust=True ensures we get adjusted Close prices
            df = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
            if not df.empty:
                # Handle cases where yfinance returns a MultiIndex DataFrame
                series = df['Close']
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                data_store[ticker] = series
            else:
                failed_tickers.append(ticker)
        except Exception:
            failed_tickers.append(ticker)

    # 4. DATA ASSEMBLY & CLEANING
    final_df = pd.DataFrame(data_store)
    
    if final_df.empty:
        logger.error("❌ CRITICAL: No data recovered from Yahoo Finance.")
        return

    # Use ffill/bfill to preserve the 779-day depth (anti-fragmentation)
    final_df = final_df.ffill().bfill()
    
    # 5. ARCHIVING WITH TIMESTAMP (The requested fix)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Save as the main pilot file and as a timestamped archive
    main_file = os.path.join(raw_dir, "euro_pilot_100.csv")
    archive_file = os.path.join(raw_dir, f"euro_pilot_100_{timestamp}.csv")
    
    try:
        final_df.to_csv(main_file)
        final_df.to_csv(archive_file)
        
        # 6. FINAL DATA QUALITY REPORT
        print("\n" + "="*60)
        print(f"📊 DATA QUALITY REPORT - {timestamp}")
        print("="*60)
        print(f"✅ Target Assets     : {len(all_tickers)}")
        print(f"✅ Recovered Assets  : {final_df.shape[1]}")
        print(f"✅ Historical Rows   : {len(final_df)} days")
        print(f"❌ Failed Tickers    : {len(failed_tickers)}")
        if failed_tickers:
            print(f"⚠️ Sample Failures  : {', '.join(failed_tickers[:5])}")
        print("-" * 60)
        print(f"💾 MAIN FILE        : {main_file}")
        print(f"💾 ARCHIVE          : {archive_file}")
        print("="*60 + "\n")
        
    except Exception as e:
        logger.error(f"💥 Failed to write files to disk: {e}")

if __name__ == "__main__":
    harvest_century_manifold()