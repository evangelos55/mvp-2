import pandas as pd
import os
import sys
import logging
from datetime import datetime

# =================================================================
# SYNOPSIS
# =================================================================
# Purpose: Identify "Orphan Assets" in the Fisher-Rao Manifold.
# Method: 
#   1. Scans 'pca_loadings.csv' to find the top contributor for each PC.
#   2. Validates if that asset exists in sector_map.csv/continent_map.csv.
#   3. Outputs a gap-analysis report to fix the "90% Unknown" issue.
# =================================================================

# Path Resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))

# Logging Setup
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
log_file = os.path.join(LOG_DIR, f"audit_labels_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("AuditScanner")

def run_label_audit():
    logger.info("🔍 Initiating Manifold Label Audit...")
    
    try:
        # 1. Load Data
        loadings_path = os.path.join(PROJECT_ROOT, "data/reference/pca_loadings.csv")
        sector_path = os.path.join(PROJECT_ROOT, "data/reference/sector_map.csv")
        
        if not os.path.exists(loadings_path):
            logger.error(f"Missing Loadings File: {loadings_path}")
            return

        df_loadings = pd.read_csv(loadings_path, index_col=0)
        df_sectors = pd.read_csv(sector_path).set_index("Asset")
        
        logger.info(f"📊 Manifold Rank: {df_loadings.shape[1]} Dimensions (PCs)")
        
        # 2. Gap Analysis
        missing_assets = []
        coverage_count = 0
        
        for pc_col in df_loadings.columns:
            try:
                # Identify the asset with the highest absolute loading
                dominant_asset = df_loadings[pc_col].abs().idxmax()
                
                if dominant_asset not in df_sectors.index:
                    missing_assets.append({
                        "PC": pc_col,
                        "Dominant_Asset": dominant_asset,
                        "Status": "MISSING_FROM_MAPPING"
                    })
                else:
                    coverage_count += 1
            except Exception as pc_err:
                logger.warning(f"Error processing {pc_col}: {pc_err}")

        # 3. Final Report
        coverage_pct = (coverage_count / df_loadings.shape[1]) * 100
        logger.info(f"✅ Current Visualization Coverage: {coverage_pct:.2f}%")
        
        if missing_assets:
            df_missing = pd.DataFrame(missing_assets)
            output_csv = os.path.join(PROJECT_ROOT, "data/processed/audit_missing_labels.csv")
            df_missing.to_csv(output_csv, index=False)
            
            logger.warning(f"⚠️ {len(missing_assets)} PCs are currently unmapped.")
            logger.info(f"📋 Missing labels exported to: {output_csv}")
            
            # Print top gaps for immediate correction
            print("\n--- TOP ASSETS TO MAP (ACTION REQUIRED) ---")
            print(df_missing.head(20).to_string(index=False))
            print("-------------------------------------------\n")
        else:
            logger.info("🎉 Audit Successful: 100% Label Coverage achieved.")

    except Exception as e:
        logger.critical(f"💥 Audit Crash: {e}", exc_info=True)

if __name__ == "__main__":
    run_label_audit()