import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def verify_pilot_dataset(file_path="data/raw/euro_pilot_77.csv"):
    """
    Certifies the integrity of the Euro-Alternative dataset for Manifold processing.
    """
    if not os.path.exists(file_path):
        logging.error(f"❌ File not found at {file_path}")
        return False

    # Load the data
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    n_rows, n_cols = df.shape
    
    logging.info(f"🔍 Auditing Dataset: {file_path}")
    logging.info(f"📊 Dimensions: {n_rows} observations across {n_cols} assets.")

    # 1. Dimension Audit
    if n_cols != 77:
        logging.warning(f"⚠️ Dimension Mismatch: Found {n_cols}, expected 77.")
    else:
        logging.info("✅ Dimension Match: 77/77 assets present.")

    # 2. Null Value Audit
    null_count = df.isnull().sum().sum()
    if null_count > 0:
        logging.error(f"❌ Integrity Failure: {null_count} NaN values detected.")
        return False
    else:
        logging.info("✅ Continuity Certified: Zero NaN values.")

    # 3. Variance Audit (Preventing Singular Matrices)
    # If an asset has 0 variance, the Rao-Fisher metric will fail
    low_variance_assets = df.columns[df.std() == 0].tolist()
    if low_variance_assets:
        logging.error(f"❌ Singularity Risk: Assets with zero variance found: {low_variance_assets}")
        return False
    else:
        logging.info("✅ Numerical Stability Certified: All assets show active variance.")

    logging.info("🚀 DATA CERTIFIED FOR MANIFOLD PROCESSING.")
    return True

if __name__ == "__main__":
    verify_pilot_dataset()