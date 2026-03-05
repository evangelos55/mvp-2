import yfinance as yf
import pandas as pd
import time
import os
import sys

import logging
import shutil
from datetime import datetime
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# --- Import from your config.py ---
try:
    from config import SERIES_CONFIG, SETTINGS
    print("✅ Configuration module loaded.")
except ImportError:
    print("❌ Error: config.py not found.")
    exit()

# --- Logging Configuration (Terminal + File) ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("extraction_worldwide_dashboard.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    logger.info("🚀 Extraction Worldwide Dashboard (36 Series)")
    
    # 1. Setup Directories & Paths
    output_dir = SETTINGS.get("OUTPUT_DIR", "data/raw")
    output_path = os.path.join(output_dir, "worldwide_dashboard_clean.csv")
    
    if not os.path.exists(output_dir): 
        os.makedirs(output_dir)
        logger.info(f"📁 Created directory: {output_dir}")

    # 2. Backup existing file (Delta protection)
    if os.path.exists(output_path):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        backup_path = output_path.replace(".csv", f"_{timestamp}.bak")
        shutil.copy(output_path, backup_path)
        logger.info(f"📦 Existing data archived to: {backup_path}")

    all_data, stats = {}, []
    success, errors = 0, 0
    
    # Get End Date if defined, otherwise yfinance defaults to today
    end_date = SETTINGS.get("END_DATE")

    # 3. Extraction Loop
    for name, ticker in tqdm(SERIES_CONFIG.items(), desc="🔍 Fetching Data", unit="series"):
        try:
            t = yf.Ticker(ticker)
            # Fetch using START and optional END date
            df = t.history(
                start=SETTINGS["START_DATE"], 
                end=end_date,
                auto_adjust=True
            )
            
            if not df.empty:
                # Clean index and remove timezone for seamless merging
                df.index = df.index.tz_localize(None)
                all_data[name] = df['Close']
                
                success += 1
                stats.append({"Series": name, "Rows": len(df), "Status": "✅ OK"})
                logger.info(f" ✅ {name} extracted successfully.")
            else:
                errors += 1
                stats.append({"Series": name, "Rows": 0, "Status": "⚠️ EMPTY"})
                logger.warning(f" ⚠️ No data found for {name} ({ticker})")
                
            time.sleep(SETTINGS.get("THROTTLE_DELAY", 1.2))
            
        except Exception as e:
            errors += 1
            stats.append({"Series": name, "Rows": 0, "Status": f"💥 ERROR"})
            logger.error(f" 💥 Critical error on {name}: {str(e)[:30]}")

    # 4. Final Logged Report
    stats_df = pd.DataFrame(stats)
    report_header = "\n" + "="*55 + "\n📊 EXTRACTION SUMMARY REPORT\n" + "="*55
    logger.info(report_header)
    
    table_lines = stats_df.to_string(index=False).split('\n')
    for line in table_lines:
        logger.info(f"  {line}")

    if all_data:
        # Align series (Inner Join)
        clean_df = pd.DataFrame(all_data).dropna()
        clean_df.to_csv(output_path)
        
        summary_footer = (
            "\n" + "-"*55 +
            f"\n ✨ Total Success: {success} | ❌ Total Errors: {errors}" +
            f"\n 💾 MATRIX READY: {output_path}" +
            f"\n 📈 Dimensions: {clean_df.shape[0]} Rows x {clean_df.shape[1]} Columns" +
            "\n" + "="*55
        )
        logger.info(summary_footer)
        
        if clean_df.shape[1] < 73:
            logger.warning(f" 🚩 ALERT: Only {clean_df.shape[1]}/73 series are synchronized.")
    else:
        logger.critical(" 💀 Critical Failure: No data was collected.")

if __name__ == "__main__":
    main()