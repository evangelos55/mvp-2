import pandas as pd
import numpy as np
import os
import sys
import json
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import shutil

# --- CONFIGURATION ---
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
ARCHIVE_DIR = os.path.join(PROJECT_ROOT, "reports", f"RUN_{RUN_ID}")
os.makedirs(ARCHIVE_DIR, exist_ok=True)

if PROJECT_ROOT not in sys.path: sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("AlphaOrchestrator")

# --- MAPPING INTELLIGENT ---
def get_alpha_mapping():
    json_path = os.path.join(PROJECT_ROOT, "config/universes/euro_alternative_100.json")
    with open(json_path, 'r') as f: config = json.load(f)
    
    mapping = {}
    # 1. Map des Tailles (Startup, Small, Medium, Large)
    size_map = {}
    for size, tickers in config.get('pe_segmentation', {}).items():
        for t in tickers: size_map[t] = size.replace('_', ' ').title()
    
    # 2. Map des Pays et Secteurs (depuis les groupes)
    for group, tickers in config.get('tickers', {}).items():
        parts = group.split('_')
        country = parts[-1].capitalize() if len(parts) > 1 else "Global"
        sector = parts[0].replace('_', ' ').title()
        
        for t in tickers:
            mapping[t] = {
                "Country": country,
                "Sector": sector,
                "Size": size_map.get(t, "Other")
            }
    return mapping

def run_full_report():
    # Chargement Data
    df_geom = pd.read_csv(os.path.join(PROJECT_ROOT, "data/processed/geometry_data.csv"), index_col=0, parse_dates=True)
    df_loadings = pd.read_csv(os.path.join(PROJECT_ROOT, "data/reference/pca_loadings.csv"), index_col=0)
    df_factors = pd.read_csv(os.path.join(PROJECT_ROOT, "data/reference/pca_factors.csv"), index_col=0)
    
    alpha_map = get_alpha_mapping()
    last_date = df_geom.index[-1].strftime("%Y-%m-%d")

    # Inférence du profil PC
    pc_data = []
    for col in df_loadings.columns:
        top_asset = df_loadings[col].abs().idxmax()
        meta = alpha_map.get(top_asset, {"Country": "Global", "Sector": "Macro", "Size": "Other"})
        pc_data.append({"PC": col, "Sector_Dominant": f"{meta['Country']} {meta['Size']}", "Size": meta['Size'], "Country": meta['Country']})
    df_profile = pd.DataFrame(pc_data)

    # Calcul Ricci (Contagion)
    from src.manifold_geometry import compute_ricci_matrix_full
    from src.viz.visualize_cone import plot_geometric_cone
    from src.viz.visualize_risk_map import plot_risk_geometry_map
    from src.viz.visualizer import plot_systemic_stress_report, plot_ricci_tomography_full, plot_ricci_tomography_top20

    ricci = compute_ricci_matrix_full(df_factors.iloc[-21:].cov().values)
    
    # --- PRODUCTION DES 7 FIGURES ---
    logger.info("🎨 Génération des 7 Figures Stratégiques...")

    # FIG 1: Cone
    f1, _ = plot_geometric_cone(df_geom['Dp_Global'].values[-60:], df_geom['Ricci_Min'].values[-60:], snapshot_date=last_date)
    f1.savefig(os.path.join(ARCHIVE_DIR, "FIG1_CONE.png")); plt.close(f1)

    # FIG 2: Risk Map (Labellisée)
    f2, _ = plot_risk_geometry_map(np.abs(ricci), np.diag(ricci), np.abs(ricci).sum(axis=1), df_profile, snapshot_date=last_date)
    f2.savefig(os.path.join(ARCHIVE_DIR, "FIG2_RISK_MAP.png")); plt.close(f2)

    # FIG 3 & 4: Tomographies (Forçage)
    plot_ricci_tomography_full(ricci, timestamp=last_date)
    plot_ricci_tomography_top20(ricci, timestamp=last_date)
    for f in [f"ricci_tomography_full_{last_date}.png", f"ricci_tomography_top20_{last_date}.png"]:
        src = os.path.join(PROJECT_ROOT, "data/processed", f)
        if os.path.exists(src): shutil.move(src, os.path.join(ARCHIVE_DIR, f"FIG_{f}"))

    # FIG 6: Stress Report
    plot_systemic_stress_report(os.path.join(PROJECT_ROOT, "data/processed/geometry_data.csv"))
    src_6 = os.path.join(PROJECT_ROOT, "data/processed", f"systemic_stress_report_{last_date}.png")
    if os.path.exists(src_6): shutil.move(src_6, os.path.join(ARCHIVE_DIR, "FIG6_STRESS.png"))

    # FIG 7: NEW - ALPHA MATRIX (Bâtonnets Pays vs Taille)
    plt.figure(figsize=(12, 6))
    alpha_data = df_profile[df_profile['Country'].isin(['Germany', 'France', 'Spain', 'Portugal'])]
    # On simule ici la survie par PC (proxy pour l'exemple, à lier au TSS local)
    sns.countplot(data=alpha_data, x='Country', hue='Size', palette='viridis')
    plt.title(f"Alpha Matrix: Corporate Segmentation across 4 Pillars ({last_date})")
    plt.legend(title="Corporate Type", bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    plt.savefig(os.path.join(ARCHIVE_DIR, "FIG7_ALPHA_BARS.png"), dpi=300); plt.close()

    logger.info(f"🏁 ARCHIVE COMPLETE : {ARCHIVE_DIR} (7 Figures)")

if __name__ == "__main__":
    run_full_report()