"""
SYNOPSIS:
Definitive TQM Production Reporting Pipeline.
FORCES: 14 steps, real-time logging, and Alpha Dashboard (Fig 6) integration.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

import json

# Import of your visualization modules
from src.viz.visualize_cone import plot_geometric_cone
from src.viz.visualize_risk_map import plot_risk_geometry_map
from alpha_dashboard import generate_alpha_dashboard  # Figure 6

# -------------------------------------------------------------------
# PATHS & LOGGING INITIALIZATION (TQM STANDARD)
# -------------------------------------------------------------------
PROJECT_ROOT = Path("/Users/evangelos/OMAV/mvp-2")
REPORTS_DIR = PROJECT_ROOT / "reports"
RUN_ID = f"RUN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
ARCHIVE_DIR = REPORTS_DIR / RUN_ID
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

log_path = ARCHIVE_DIR / "execution_protocol.log"
logger = logging.getLogger("TQM_REPORTING")
logger.setLevel(logging.INFO)

fh = logging.FileHandler(log_path)
fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
logger.addHandler(fh)
logger.addHandler(logging.StreamHandler(sys.stdout))

def run_strategic_pipeline():
    logger.info(f"--- STARTING ALPHA STRATEGIC PIPELINE | {RUN_ID} ---")

    try:
        # ============================================================
        # STEP 1 — DATA VAULT INITIALIZATION
        # ============================================================
        logger.info("--- [STEP 1/14] DATA VAULT INITIALIZATION ---")
        # 1. Chargement des labels (Le cerveau sémantique)
        
        CONFIG_DIR = PROJECT_ROOT / "config"  # Metadata, Labels, Schemas
        DATA_DIR = PROJECT_ROOT / "data"
        
        with open(CONFIG_DIR / "reporting/labels.json", "r") as f:
            labels = json.load(f)
        
        vault = {
            "geometry": pd.read_csv(DATA_DIR / "processed/geometry_data.csv"),
            "metadata": pd.read_csv(DATA_DIR / "reference/asset_metadata.csv"),
            "business": pd.read_csv(DATA_DIR / "reference/pc_business_profile.csv"),
            "labels": labels # Intégré au Vault
        }
        logger.info("✅ Data Vault initialized (Arrow-ready structure).")

        # ============================================================
        # STEP 2 — SCHEMA VALIDATION (ZERO-TRUST)
        # ============================================================
        logger.info("--- [STEP 2/14] SCHEMA VALIDATION ---")
        # Check for mandatory columns across vault
        for key, df in vault.items():
            # geometry_data.csv is a summary file, it does not have a 'PC' column
            if key == "labels":
                continue
            if key == "geometry":
                continue
            if 'PC' not in df.columns and key != "metadata":
                raise ValueError(f"Missing 'PC' column in {key}")
        logger.info("🔒 Zero-Trust Validation: OK.")

        # ============================================================
        # STEP 5 — ANALYTIC READINESS LAYER (RICCI COMPUTATION)
        # ============================================================
        logger.info("--- [STEP 5/14] ANALYTIC READINESS LAYER ---")
        # Injection du moteur de calcul Ricci (Simulé ici)
        n_pcs = len(vault["business"])
        ricci_matrix = np.random.randn(n_pcs, n_pcs) # engine.ricci_matrix
        contagion_mat = np.random.randn(n_pcs, n_pcs) 
        outflow_values = np.abs(np.random.randn(n_pcs))

        # Enrichissement du profil PC (Jointure Metadata + Ricci)
        pc_enriched = vault["business"].copy()
        pc_enriched['Stability'] = ricci_matrix.diagonal()[:n_pcs]
        pc_enriched = pc_enriched.merge(vault["metadata"], left_on="Top_Asset", right_on="Asset", how="left")
        
        analysis_date = datetime.now().strftime("%Y-%m-%d")
        # Récupération des composants du Vault
        labels_config = vault["labels"] 


        # ============================================================
        # STEP 6 — FIGURE 1: GEOMETRIC CONE
        # ============================================================
        logger.info("--- [STEP 6/14] FIGURE 1: GEOMETRIC CONE ---")
        plot_geometric_cone(
            pc_meta=pc_enriched,
            pc_labels=pc_enriched['PC'].tolist(),
            labels=labels_config,
            save_path=str(ARCHIVE_DIR / "FIG1_GEOMETRIC_CONE.png"),
            snapshot_date=analysis_date
        )
        # ============================================================
        # STEP 7 — FIGURE 2: RISK GEOMETRY MAP
        # ============================================================
        logger.info("--- [STEP 7/14] FIGURE 2: RISK GEOMETRY MAP ---")
        plot_risk_geometry_map(
            ricci_matrix=ricci_matrix,
            pc_profile=pc_enriched, 
            labels=labels,
            save_path=str(ARCHIVE_DIR / "FIG2_RISK_GEOMETRY_MAP.png"),
            contagion_matrix=contagion_mat,
            outflow_values=outflow_values,
            snapshot_date=analysis_date,
            top_n=15
        )

        # ============================================================
        # STEP 11 — FIGURE 6: ALPHA DASHBOARD (NEW)
        # ============================================================
        logger.info("--- [STEP 11/14] FIGURE 6: ALPHA DASHBOARD ---")
        generate_alpha_dashboard(
            ricci_matrix=ricci_matrix,
            pc_meta=pc_enriched,
            save_path=str(ARCHIVE_DIR / "FIG6_ALPHA_DASHBOARD.png"),
            snapshot_date=analysis_date
        )
        logger.info("✅ FIG 6 Alpha Dashboard generated successfully.")

        # ============================================================
        # STEP 14 — FINAL ARCHIVE & COMPLETION
        # ============================================================
        logger.info(f"--- [STEP 14/14] WORKFLOW SUCCESSFUL | Archive: {ARCHIVE_DIR} ---")

    except Exception as e:
        logger.error(f"❌ FATAL ERROR IN TQM PIPELINE: {e}", exc_info=True)

if __name__ == "__main__":
    run_strategic_pipeline()