import pandas as pd
import numpy as np
import os
import sys
import logging
import glob
import matplotlib.pyplot as plt
from datetime import datetime

# =================================================================
# SECTION 1: INDUSTRIAL PATH BOOTSTRAP
# =================================================================
REPORTING_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(REPORTING_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))

# Registration of directories in sys.path for cross-module access
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Logging Setup
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
log_file = os.path.join(LOG_DIR, f"strategic_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("VisualOrchestrator")

# =================================================================
# SECTION 2: PRODUCTION MODULE IMPORTS
# =================================================================
try:
    # Viz modules
    from src.viz.visualize_cone import plot_geometric_cone
    from src.viz.visualize_risk_map import plot_risk_geometry_map
    from src.viz.visualize_contagion import plot_contagion_force
    from src.viz.visualizer import (
        plot_systemic_stress_report, 
        plot_ricci_tomography_full, 
        plot_ricci_tomography_top20
    )
    # Analysis & Mapping modules
    from src.manifold_geometry import compute_ricci_matrix_full
    from src.pc_mapping import infer_sector_for_pc, infer_continent_for_pc
    
    logger.info("🚀 All production modules successfully linked.")
except ImportError as e:
    logger.critical(f"💥 Critical Import Failure: {e}")
    sys.exit(1)

# =================================================================
# SECTION 3: UTILS & DATA RECONSTRUCTION
# =================================================================
def get_latest_file(pattern):
    files = glob.glob(os.path.join(PROJECT_ROOT, pattern), recursive=True)
    return max(files, key=os.path.getctime) if files else None

def run_visualization_suite(csv_path="data/processed/geometry_data.csv"):
    logger.info(f"🎨 Starting high-fidelity suite for: {csv_path}")
    
    # --- Load Data ---
    abs_csv_path = os.path.join(PROJECT_ROOT, csv_path)
    if not os.path.exists(abs_csv_path):
        logger.error(f"❌ Input file missing: {abs_csv_path}")
        return

    df_geom = pd.read_csv(abs_csv_path, index_col=0, parse_dates=True)
    last_date = df_geom.index[-1].strftime("%Y-%m-%d")
    
    # Locate artifacts
    factors_file = get_latest_file("**/pca_factors_*.csv")
    loadings_file = get_latest_file("**/pca_loadings_*.csv")
    sector_file = get_latest_file("**/sector_map.csv")
    continent_file = get_latest_file("**/continent_map.csv")
    
    df_factors = pd.read_csv(factors_file, index_col=0)
    df_loadings = pd.read_csv(loadings_file, index_col=0)
    df_sectors = pd.read_csv(sector_file).set_index("Asset")
    df_continents = pd.read_csv(continent_file).set_index("Asset")
    
    n_dim = df_factors.shape[1]
    pc_labels = [f"PC{i+1}" for i in range(n_dim)]

    # --- Reconstruct Geometric Tensors (Fisher-Rao) ---
    logger.info(f"📐 Reconstructing manifold tensors for {n_dim} components...")
    last_window_cov = df_factors.iloc[-21:].cov().values
    ricci_matrix = compute_ricci_matrix_full(last_window_cov)
    torsion_values = np.diag(ricci_matrix)
    contagion_matrix = np.abs(ricci_matrix)
    np.fill_diagonal(contagion_matrix, 0)
    outflow_values = contagion_matrix.sum(axis=1)

    # --- Build PC Profile using pc_mapping.py (Fix for 'PC' Error) ---
    logger.info("🛠️ Mapping PC components to sectors and continents...")
    sector_dict = df_sectors["Sector"].to_dict()
    continent_dict = df_continents["Continent"].to_dict()
    
    pc_data = []
    for pc_col in df_loadings.columns:
        pc_data.append({
            "PC": pc_col,
            "Sector": infer_sector_for_pc(df_loadings[pc_col], sector_dict),
            "Continent": infer_continent_for_pc(df_loadings[pc_col], continent_dict)
        })
    pc_profile = pd.DataFrame(pc_data)
    
    # Crucial mapping for visualize_risk_map.py specifically
    pc_profile_viz = pc_profile.rename(columns={
        "Sector": "Sector_Dominant", 
        "Continent": "Continent_Dominant"
    })

    # =================================================================
    # SECTION 4: PROTECTED GRAPH GENERATION
    # =================================================================
    output_dir = os.path.join(PROJECT_ROOT, "data/processed")

    # FIG 1: CONE (Fisher-Rao Stability)
    try:
        logger.info("Generating Fig 1: Geometric Cone...")
        fig1, _ = plot_geometric_cone(
            Dp=df_geom['Dp_Global'].values[-60:], 
            Ricci=df_geom['Ricci_Min'].values[-60:],
            pc_labels=pc_labels[-60:], 
            snapshot_date=last_date
        )
        fig1.savefig(os.path.join(output_dir, f"geometric_cone_{last_date}.png"), dpi=300, bbox_inches='tight')
        plt.close(fig1)
        logger.info("✅ Fig 1: Success.")
    except Exception as e:
        logger.error(f"❌ Fig 1 Failure: {e}")

    # FIG 2: RISK MAP (Topology)
    try:
        logger.info("Generating Fig 2: Structural Risk Map...")
        fig2, _ = plot_risk_geometry_map(
            contagion_matrix=contagion_matrix,
            torsion_values=torsion_values,
            outflow_values=outflow_values,
            pc_profile=pc_profile_viz, 
            snapshot_date=last_date
        )
        fig2.savefig(os.path.join(output_dir, f"risk_map_{last_date}.png"), dpi=300, bbox_inches='tight')
        plt.close(fig2)
        logger.info("✅ Fig 2: Success.")
    except Exception as e:
        logger.error(f"❌ Fig 2 Failure: {e}")

    # FIG 3 & 4: RICCI TOMOGRAPHY
    try:
        logger.info("Generating Figs 3 & 4: Tomographies...")
        plot_ricci_tomography_top20(ricci_matrix, timestamp=last_date)
        plot_ricci_tomography_full(ricci_matrix, timestamp=last_date)
        logger.info("✅ Figs 3 & 4: Success.")
    except Exception as e:
        logger.error(f"❌ Figs 3/4 Failure: {e}")

    # FIG 5: CONTAGION FORCE
    try:
        logger.info("Generating Fig 5: Contagion Dynamics...")
        fig5, _ = plot_contagion_force(
            contagion_matrix=contagion_matrix,
            twist_values=torsion_values,
            pc_labels=pc_labels, 
            snapshot_date=last_date
        )
        fig5.savefig(os.path.join(output_dir, f"contagion_force_{last_date}.png"), dpi=300, bbox_inches='tight')
        plt.close(fig5)
        logger.info("✅ Fig 5: Success.")
    except Exception as e:
        logger.error(f"❌ Fig 5 Failure: {e}")

    # FIG 6: SYSTEMIC STRESS REPORT
    try:
        logger.info("Generating Fig 6: Systemic Stress Report...")
        df_report = df_geom.copy()
        df_report['Manifold_Velocity'] = df_geom['TSS_Global'].diff().abs().fillna(0)
        df_report['FCI'] = df_geom['FCI_Dynamic']
        temp_csv = os.path.join(output_dir, "temp_report.csv")
        df_report.to_csv(temp_csv)
        plot_systemic_stress_report(temp_csv)
        logger.info("✅ Fig 6: Success.")
    except Exception as e:
        logger.error(f"❌ Fig 6 Failure: {e}")

    logger.info(f"🏁 Suite Complete. Log: {log_file}")

if __name__ == "__main__":
    run_visualization_suite()