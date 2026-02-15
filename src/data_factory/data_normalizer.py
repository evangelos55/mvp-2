import pandas as pd
import numpy as np
import os
import logging
import sys
from sklearn.preprocessing import StandardScaler

# --- Step 1: Parent Directory Imports (to access config) ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

try:
    from config import SETTINGS
    logger_msg = "✅ Config loaded in Normalizer."
except ImportError:
    SETTINGS = {"START_DATE": "2024-01-01"}

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("DataNormalizer")

class DataNormalizer:
    def __init__(self, input_file="data/raw/paper3_82_series_master.csv", 
                 output_file="data/raw/paper3_82_normalized.csv"):
        self.input_file = input_file
        self.output_file = output_file

    def clean_and_normalize(self):
        if not os.path.exists(self.input_file):
            logger.error(f"❌ Input file missing: {self.input_file}")
            return False

        # 1. Load raw data
        df = pd.read_csv(self.input_file, index_col=0, parse_dates=True)
        logger.info(f"🚀 Processing Matrix: {df.shape}")

        # 2. Separation of logic: Rates/Spreads vs Prices
        # We don't use log-returns for series that cross zero or are already in %
        rate_cols = [col for col in df.columns if any(x in col for x in ["Spread", "Bill", "Yield", "Rate"])]
        price_cols = [col for col in df.columns if col not in rate_cols]

        df_ret = pd.DataFrame(index=df.index)

        # 3. Handle Price-based series (Log-Returns)
        # Use clip to avoid log(0) which caused the ValueError
        df_ret[price_cols] = np.log(df[price_cols].clip(lower=1e-6) / df[price_cols].clip(lower=1e-6).shift(1))

        # 4. Handle Rate-based series (Arithmetic Diff)
        # Arithmetic difference handles the crossing of 0.0 in spreads
        df_ret[rate_cols] = df[rate_cols].diff()

        # 5. Security: Replace Infinities (Inf/-Inf) and drop the empty first row
        df_ret.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_ret.dropna(how='all', inplace=True)

        # 6. Dimensional Integrity: Drop constant columns (std=0)
        # This prevents the StandardScaler from crashing (division by zero)
        df_ret = df_ret.loc[:, df_ret.std() > 1e-10]
        
        # 7. Final Imputation
        df_ret.fillna(0, inplace=True)

        # 8. Feature Scaling (StandardScaler)
        # Transforms data into Z-scores (mean=0, std=1) for PCA
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(df_ret)
        
        df_final = pd.DataFrame(scaled_values, index=df_ret.index, columns=df_ret.columns)

        # Save to processed folder
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        df_final.to_csv(self.output_file)
        
        logger.info(f"✨ Normalization Success: {df_final.shape} saved to {self.output_file}")
        return True

if __name__ == "__main__":
    normalizer = DataNormalizer()
    normalizer.clean_and_normalize()