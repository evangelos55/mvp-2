import pandas as pd
import numpy as np
import os
import sys
import logging
import glob
import matplotlib.pyplot as plt
from datetime import datetime
import shutil

# =================================================================
# SECTION 1: INDUSTRIAL PATH & ARCHIVE BOOTSTRAP
# =================================================================
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
REPORTING_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(REPORTING_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))

# Création d'un dossier unique pour ce RUN dans 'reports'
ARCHIVE_DIR = os.path.join(PROJECT_ROOT, "reports", f"RUN_{RUN_ID}")
os.makedirs(ARCHIVE_DIR, exist_ok=True)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Logging (Ecrit dans l'archive du run)
log_file = os.path.join(ARCHIVE_DIR, "session.log")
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
    from src.viz.visualize_cone import plot_geometric_cone
    from src.viz.visualize_risk_map import plot_risk_geometry_map
    from src.viz.visualize_contagion import plot_contagion_force
    from src.viz.visualizer import plot_systemic_stress_report, plot_ricci_tomography_full
    from src.manifold_geometry import compute_ricci_matrix_full
    from src.pc_mapping import infer_sector_for_pc, infer_continent_for_pc
    logger.info("🚀 Modules linked. Ready for versioned run.")
except ImportError as e:
    logger.critical(f"💥 Import Failure: {e}")
    sys.exit(1)

# =================================================================
# SECTION 3: DATA LOADING
# =================================================================
def run_visualization_suite():
    # Chemins des données (les plus récentes)
    loadings_path = os.path.join(PROJECT_ROOT, "data/reference/pca_loadings.csv")
    factors_path = os.path.join(PROJECT_ROOT, "data/reference/pca_factors_data.csv")
    geom_path = os.path.join(PROJECT_ROOT, "data/processed/geometry_data.csv")
    
    df_loadings = pd.read_csv(loadings_path, index_col=0)
    df_factors = pd.read_csv(factors_path, index_col=0)
    df_geom = pd.read_csv(geom_path, index_col=0, parse_dates=True)
    
    df_sectors = pd.read_csv(os.path.join(PROJECT_ROOT, "data/reference/sector_map.csv")).set_index("Asset")
    df_continents = pd.read_csv(os.path.join(PROJECT_ROOT, "data/reference/continent_map.csv")).set_index("Asset")
    
    n_dim = df_loadings.shape[1]
    logger.info(f"📊 Processing {n_dim} dimensions.")

    # Mapping PC -> Metadata (Fix Unknowns)
    sector_map = df_sectors["Sector"].to_dict()
    cont_map = df_continents["Continent"].to_dict()
    
    pc_profile_data = []
    for pc in df_loadings.columns:
        pc_profile_data.append({
            "PC": pc,
            "Sector_Dominant": infer_sector_for_pc(df_loadings[pc], sector_map),
            "Continent_Dominant": infer_continent_for_pc(df_loadings[pc], cont_map)
        })
    pc_profile = pd.DataFrame(pc_profile_data)

    # Reconstruct Geometry
    last_window_cov = df_factors.iloc[-21:].cov().values
    ricci_matrix = compute_ricci_matrix_full(last_window_cov)
    torsion = np.diag(ricci_matrix)
    contagion = np.abs(ricci_matrix)
    np.fill_diagonal(contagion, 0)
    outflow = contagion.sum(axis=1)
    
    last_date = df_geom.index[-1].strftime("%Y-%m-%d")

    # =================================================================
    # SECTION 4: VERSIONED PLOTTING
    # =================================================================
    
    # 1. FIG 1: CONE
    try:
        fig, _ = plot_geometric_cone(df_geom['Dp_Global'].values[-60:], df_geom['Ricci_Min'].values[-60:], snapshot_date=last_date)
        fig.savefig(os.path.join(ARCHIVE_DIR, f"FIG1_CONE_{RUN_ID}.png"), dpi=300)
        plt.close(fig)
    except Exception as e: logger.error(f"Error Fig 1: {e}")

    # 2. FIG 2: RISK MAP
    try:
        fig, _ = plot_risk_geometry_map(contagion, torsion, outflow, pc_profile, snapshot_date=last_date)
        fig.savefig(os.path.join(ARCHIVE_DIR, f"FIG2_RISK_MAP_{RUN_ID}.png"), dpi=300)
        plt.close(fig)
    except Exception as e: logger.error(f"Error Fig 2: {e}")

    # 3. FIG 5: CONTAGION
    try:
        fig, _ = plot_contagion_force(contagion, torsion, pc_labels=df_loadings.columns.tolist(), snapshot_date=last_date)
        fig.savefig(os.path.join(ARCHIVE_DIR, f"FIG5_CONTAGION_{RUN_ID}.png"), dpi=300)
        plt.close(fig)
    except Exception as e: logger.error(f"Error Fig 5: {e}")

    # 4. RICCI TOMOGRAPHY
    plot_ricci_tomography_full(ricci_matrix, timestamp=last_date)
    # Déplacement du fichier généré par défaut
    src_ricci = os.path.join(PROJECT_ROOT, "data/processed", f"ricci_tomography_full_{last_date}.png")
    if os.path.exists(src_ricci):
        shutil.move(src_ricci, os.path.join(ARCHIVE_DIR, f"FIG3_RICCI_TOMO_{RUN_ID}.png"))

    logger.info(f"🏁 RUN {RUN_ID} COMPLETE. Archive: {ARCHIVE_DIR}")

if __name__ == "__main__":
    run_visualization_suite()