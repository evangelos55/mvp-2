import os
import sys
import time
import logging
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from tqdm import tqdm
from datetime import datetime

# --- Step 1: Parent Directory Imports ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from config import SETTINGS 
    from config_data import TICKERS_MASTER, SETTINGS_MVP2
    logger_msg = "✅ Config files loaded successfully."
except ImportError as e:
    print(f"❌ Critical Error: config.py or config_data.py missing. {e}")
    sys.exit(1)

# --- Step 2: Logging Configuration ---
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("logs/data_factory_extraction.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("DataFactory")

class DataFactory:
    def __init__(self):
        self.api_key = SETTINGS.get("FRED_API_KEY")
        self.start_date = SETTINGS.get("START_DATE", "2024-01-01")
        self.settings = SETTINGS_MVP2
        self.tickers = TICKERS_MASTER
        self.output_path = os.path.join("data", "raw", "paper3_82_series_master.csv")

    def fetch_yahoo(self, name, ticker):
        """Fetches market data with MultiIndex and Timezone handling."""
        try:
            df = yf.download(ticker, start=self.start_date, progress=False, auto_adjust=True)
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    series = df['Close'][ticker]
                else:
                    series = df['Close']
                return series.tz_localize(None)
        except Exception as e:
            logger.error(f"❌ Yahoo error for {name} ({ticker}): {e}")
        return None

    def fetch_fred(self, series_id):
        """Fetches macro data starting strictly from START_DATE."""
        if not self.api_key:
            return None
        
        url = (f"https://api.stlouisfed.org/fred/series/observations?series_id={series_id}"
               f"&api_key={self.api_key}&observation_start={self.start_date}&file_type=json")
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            data = response.json().get('observations', [])
            if data:
                df = pd.DataFrame(data)
                df['date'] = pd.to_datetime(df['date'])
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
                return df.set_index('date')['value']
        except Exception as e:
            logger.error(f"❌ FRED error for {series_id}: {e}")
        return None

    def build_matrix(self):
        logger.info(f"🚀 Starting Extraction: Target {self.settings['TOTAL_DIMENSIONS']} Dimensions")
        all_series = {}
        
        # --- PHASE 1: Market Series ---
        market_keys = [k for k in self.tickers.keys() if not k.startswith("CPI_") 
                       and not any(m in k for m in ["Fed_", "M2_", "Unemployment", "Sentiment", "Retail", "IP"])]
        
        for name in tqdm(market_keys, desc="📈 Phase 1: Market Data"):
            ticker = self.tickers[name]
            s = self.fetch_yahoo(name, ticker)
            if s is not None:
                all_series[name] = s
            time.sleep(self.settings.get("THROTTLE_DELAY", 1.2))

        # --- PHASE 2: Macro Series ---
        macro_keys = [k for k in self.tickers.keys() if k not in all_series]
        for name in tqdm(macro_keys, desc="📥 Phase 2: Macro Data"):
            ticker = self.tickers[name]
            s = self.fetch_fred(ticker)
            if s is not None:
                all_series[name] = s

        # --- PHASE 3: Alignment, Logic & Saving ---
        if not all_series:
            logger.critical("💀 Zero data collected. Aborting.")
            return

        master_df = pd.DataFrame(all_series)
        
        # 1. FIX: Calculate Yield Spread with correct column name
        # Replaced "US_10Y_Treasury_Yield" with "US_10Y_Yield" as per your master CSV
        if "US_10Y_Yield" in master_df.columns and "US_3M_Bill" in master_df.columns:
            master_df["Yield_Spread_10Y_3M"] = master_df["US_10Y_Yield"] - master_df["US_3M_Bill"]
            logger.info("📊 Calculated Internal Yield Spread (10Y - 3M).")

        # 2. Synchronize: Forward-fill only
        master_df.ffill(inplace=True)

        # 3. Strict Date Filtering
        start_ts = pd.to_datetime(self.start_date)
        master_df = master_df[master_df.index >= start_ts]

        # 4. Clean: Keep only active trading days
        msci_cols = [k for k in master_df.columns if "MSCI" in k]
        if msci_cols:
            master_df.dropna(subset=msci_cols, inplace=True)
            
        # 5. Drop any remaining columns that are completely empty (failed fetches)
        master_df.dropna(axis=1, how='all', inplace=True)

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        master_df.to_csv(self.output_path)
        
        logger.info(f"✨ Success! Final Matrix Dimensions: {master_df.shape}")
        logger.info(f"💾 Saved to: {self.output_path}")

if __name__ == "__main__":
    DataFactory().build_matrix()