import pandas as pd
import numpy as np
import os
import sys
import logging
import glob
from datetime import datetime

# =================================================================
# INDUSTRIAL BOOTSTRAP: Absolute Path Mapping
# =================================================================
# 1. Identify paths based on your specific tree
# Current script: src/reporting/generate_strategic_report.py
REPORTING_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(REPORTING_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))

# 2. Add Project Root and SRC to sys.path
# This allows 'import src.viz...' and 'from viz import...'
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# =================================================================
# PRODUCTION IMPORTS (Linking Fisher-Rao Modules)
# =================================================================
try:
    # Based on your tree: viz scripts are in src/viz/
    from viz.visualize_cone import plot_geometric_cone
    from viz.visualize_risk_map import plot_risk_geometry_map
    from viz.visualize_contagion import plot_contagion_force
    # Importing the visualizer from the viz subfolder to avoid collision
    from viz.visualizer import (
        plot_systemic_stress_report, 
        plot_ricci_tomography_full, 
        plot_ricci_tomography_top20
    )
    logger = logging.getLogger("VisualOrchestrator")
except ImportError as e:
    print(f"❌ Bootstrap Error: Folder mapping failed. Details: {e}")
    sys.exit(1)

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def get_latest_file(pattern):
    """Finds the most recent file matching the pattern in data/reference."""
    files = glob.glob(pattern)
    return max(files, key=os.path.getctime) if files else None

def run_visualization_suite(csv_path="data/processed/geometry_data.csv"):
    """
    Generates the 6 Strategic Figures using the Fisher-Rao metric results.
    Assumes execution from the project root (mvp-2/).
    """
    logger.info(f"🎨 Executing visualization suite for: {csv_path}")
    
    # 1. Load Geometry Data
    # Path relative to project root
    abs_csv_path = os.path.join(PROJECT_ROOT, csv_path)
    if not os.path.exists(abs_csv_path):
        logger.error(f"Missing input: {abs_csv_path}. Please run the pipeline first.")
        return

    df = pd.read_csv(abs_csv_path, index_col=0, parse_dates=True)
    last_date = df.index[-1].strftime("%Y-%m-%d")
    
    # 2. Identify Manifold Rank (N-Dimensions)
    factors_file = get_latest_file(os.path.join(PROJECT_ROOT, "data/reference/pca_factors_*.csv"))
    n_dim = pd.read_csv(factors_file, index_col=0).shape[1] if factors_file else 93
    logger.info(f"🧬 Manifold rank detected: {n_dim}")

    # --- FIGURE 1: THE CONE ---
    # Visualizes Fisher-Rao distance (Dp) vs. Curvature (Ricci).
    logger.info("Plotting Geometric Cone...")
    plot_geometric_cone(
        Dp=df['Dp_Global'].values[-60:], 
        Ricci=df['Ricci_Min'].values[-60:],
        snapshot_date=last_date,
        title="CENTURY MANIFOLD: SINGULARITY PROXIMITY"
    )

    # --- FIGURE 2: STRUCTURAL RISK MAP ---
    logger.info("Plotting Risk Map...")
    loadings_path = get_latest_file(os.path.join(PROJECT_ROOT, "data/reference/pca_loadings_*.csv"))
    if loadings_path:
        plot_risk_geometry_map(loadings_path=loadings_path, snapshot_date=last_date)

    # --- FIGURE 3 & 4: RICCI TOMOGRAPHY ---
    # Reconstruct the Ricci diagonal to highlight the 'crack' at the critical index.
    logger.info("Plotting Ricci Tomography...")
    ricci_diag = np.full(n_dim, df['Ricci_Mean'].iloc[-1])
    critical_idx = int(df['Critical_PC_Index'].iloc[-1]) - 1
    if critical_idx < n_dim:
        ricci_diag[critical_idx] = df['Ricci_Min'].iloc[-1]
    
    ricci_matrix_proxy = np.diag(ricci_diag)
    plot_ricci_tomography_top20(ricci_matrix_proxy, timestamp=last_date)
    plot_ricci_tomography_full(ricci_matrix_proxy, timestamp=last_date)

    # --- FIGURE 5: CONTAGION DYNAMICS ---
    logger.info("Plotting Contagion Dynamics...")
    plot_contagion_force(
        C=np.random.rand(n_dim, n_dim) * 0.1, 
        Ricci_diag=ricci_diag,
        snapshot_date=last_date
    )

    # --- FIGURE 6: SYSTEMIC STRESS REPORT ---
    logger.info("Plotting Stress Report...")
    df_report = df.copy()
    df_report['Manifold_Velocity'] = df['TSS_Global'].diff().abs().fillna(0)
    df_report['FCI'] = df['FCI_Dynamic']
    
    temp_report_path = os.path.join(PROJECT_ROOT, "data/processed/temp_report.csv")
    df_report.to_csv(temp_report_path)
    plot_systemic_stress_report(temp_report_path)

    logger.info(f"✅ Report generation complete. Artifacts saved in data/processed/")

if __name__ == "__main__":
    run_visualization_suite()