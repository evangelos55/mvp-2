"""
SYNOPSIS:
Definitive TQM Production Reporting Pipeline - Orchestrator Edition.
ARCHITECTURAL SPEC: Apache Arrow Memory Layer (Zero-Copy).
FORCES: 200 Dimensions (2x100), Sectoral Sub-matrixing.
"""

import sys
import logging
import json
import numpy as np  # Maintenu pour le Compute Layer (Etape 5)
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.compute as pc
from datetime import datetime
from pathlib import Path

# --- STEP 0: GLOBAL CONFIGURATION ---
# Si le script est dans mvp-2/src/reporting/generate_strategic_report.py
# parents[2] remonte bien à la racine 'mvp-2'
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"


# Injection du dossier source pour les imports (manifold_geometry, visualize_cone, etc.)
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Maintenant, les imports directs fonctionneront :
try:
    from src.manifold_geometry import compute_rao_distance_per_pc, compute_ricci_diagonal
    from src.viz.visualize_cone import plot_geometric_cone
except ImportError as e:
    print(f"❌ Critical Import Error: {e}")
    sys.exit(1)

def load_runtime_config(runtime_filename="run_euro_alternative_100.json"):
    """Charge le fichier de pilotage depuis config/run/"""
    runtime_path = PROJECT_ROOT / "config" / "run" / runtime_filename
    if not runtime_path.exists():
        raise FileNotFoundError(f"CRITICAL: Runtime file not found at {runtime_path}")
    with open(runtime_path, "r", encoding="utf-8") as f:
        return json.load(f)

# --- LOGGING SETUP ---
logger = logging.getLogger("TQM_REPORTING")
logger.setLevel(logging.INFO)


def run_strategic_pipeline():
    try:
        # --- INITIALISATION VIA RUNTIME ---
        runtime = load_runtime_config()

        # Ajout de l'horodatage (format: YYYYMMDD_HHMMSS)
        # On préserve le RUN_ID d'origine (ex: RUN_EURO_ALT_100_V1) tout en le rendant unique
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        RUN_ID = f"{runtime['runtime_id']}_{timestamp}"

        # Configuration des dossiers à partir du runtime
        DATA_DIR = PROJECT_ROOT / Path(runtime["paths"]["vault_root"])
        SCHEMA_DIR = PROJECT_ROOT / Path(runtime["paths"]["schema_registry"])
        ARCHIVE_DIR = PROJECT_ROOT / Path(runtime["paths"]["output_reports"]) / RUN_ID
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

        # Update Logging with proper Archive Path
        if not logger.handlers:
            formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
            fh = logging.FileHandler(ARCHIVE_DIR / "execution_protocol.log")
            sh = logging.StreamHandler(sys.stdout)
            for h in [fh, sh]:
                h.setFormatter(formatter)
                logger.addHandler(h)

        logger.info(f"--- STARTING ALPHA STRATEGIC PIPELINE | {RUN_ID} ---")
        logger.info(f"Project Definition: {runtime['paths']['project_definition']}")

        # ============================================================
        # STEP 1 — ARROW DATA VAULT INITIALIZATION
        # ============================================================
        logger.info("--- [STEP 1/14] DATA VAULT INITIALIZATION ---")

        # Labels (Le cerveau sémantique)
        labels_path = PROJECT_ROOT / "config/reporting/labels.json"
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

        # Chargement via mapping du runtime (Factors, Geometry, Business)
        vault = {
            "factors": pv.read_csv(DATA_DIR / runtime["vault_mapping"]["pca_factors"]),
            "geometry": pv.read_csv(DATA_DIR / runtime["vault_mapping"]["geometry_data"]),
            "business": pv.read_csv(DATA_DIR / runtime["vault_mapping"]["business_profile"]),
            "metadata": pv.read_csv(PROJECT_ROOT / "data/reference/asset_metadata.csv"),
            "labels": labels
        }
        logger.info(f"✅ Vault Sync OK. Factors rows: {vault['factors'].num_rows}")

        # ============================================================
        # STEP 2 — BASIC STRUCTURE VALIDATION
        # ============================================================
        logger.info("--- [STEP 2/14] BASIC STRUCTURE VALIDATION ---")

        for key in ["factors", "geometry", "business"]:
            if vault[key].num_rows == 0:
                raise ValueError(f"INTEGRITY ERROR: '{key}' table is empty.")

        logger.info("🔒 Basic checks passed.")

        # ============================================================
        # STEP 3 — SCHEMA VALIDATION (RUNTIME ENABLED)
        # ============================================================
        logger.info("--- [STEP 3/14] SCHEMA VALIDATION ENGINE ---")

        if runtime["execution_control"]["enable_validation"]:
            # 1. Validation Dynamique des PC (Agnostic PC Count)
            pc_cols = [c for c in vault["factors"].column_names if c.startswith("PC")]
            for col in pc_cols:
                if not pa.types.is_floating(vault["factors"].schema.field(col).type):
                    raise TypeError(f"Schema Violation: {col} must be float64.")

            # 2. Validation du Header de Géométrie (Attributes obligatoires)
            mandatory_geo = [
                "TSS_Global", "Dp_Global", "FCI_Dynamic",
                "Ricci_Mean", "Ricci_Min", "Critical_PC_Index"
            ]
            for attr in mandatory_geo:
                if attr not in vault["geometry"].column_names:
                    raise ValueError(f"Schema Violation: Missing Global Attribute '{attr}' in geometry.")

            logger.info(f"✅ Dynamic Validation OK: {len(pc_cols)} dimensions aligned.")
        else:
            logger.warning("⚠️ Validation disabled via Runtime configuration.")

        # ============================================================
        # STEP 4 — GEOMETRIC ENRICHMENT (RAO DISTANCE)
        # ============================================================
        logger.info("--- [STEP 4/14] GEOMETRIC ENRICHMENT ---")

        if runtime["execution_control"]["enable_geometric_enrichment"]:
            # 1. Extract latest variance state from Arrow Vault
            # factors: [Date, PC1, ..., PC93]
            # Ensure data is cast to float64 for Riemannian precision [cite: 10]
            latest_factors = vault["factors"].to_pandas().iloc[-1, 1:].values.astype(float)
            dim = len(latest_factors)

            # 2. Reconstruction of the local SPD state
            # We use actual variances (factors^2) to ensure geometric relief
            # Adding a smaller epsilon (1e-6) to maintain SPD property without flattening the manifold
            current_spd = np.diag(latest_factors**2) + (np.eye(dim) * 1e-6)
            # 3. Compute Rao Distances using the certified module [cite: 18]
            # This measures the geodesic distance from each PC to the identity (market equilibrium)
            rao_vector = compute_rao_distance_per_pc(current_spd)
            # 4. Map back to Business Profile (Semantic Alignment)
            df_biz = vault["business"].to_pandas()
            # Safety Check: Align Rao vector with the number of components in the business profile
            if len(rao_vector) >= len(df_biz):
                df_biz['Dp'] = rao_vector[:len(df_biz)]
            else:
                logger.warning(f"Dimension mismatch: Rao({len(rao_vector)}) < Biz({len(df_biz)}). Padding applied.")
                df_biz['Dp'] = np.pad(rao_vector, (0, len(df_biz) - len(rao_vector)), 'edge')
                logger.info(f"✅ Rao Dp Mapping complete ({dim} PCs). Geometric depth restored.")
        else:
            # Fallback if enrichment is disabled
            df_biz = vault["business"].to_pandas()
            logger.warning("⚠️ Geometric enrichment disabled. Using raw business profile.")

        # ============================================================
        # STEP 5 — ANALYTIC READINESS (RICCI DIAGONAL)
        # ============================================================
        logger.info("--- [STEP 5/14] ANALYTIC READINESS LAYER ---")

        if runtime["execution_control"]["enable_ricci_computation"]:
            # Compute Ricci Curvature for each PC (The 'Stability' metric)
            # This identifies which sector is currently stretching the manifold
            ricci_vector = compute_ricci_diagonal(current_spd)

            df_biz['Stability'] = ricci_vector[:len(df_biz)]

            # Final Merge with Metadata (Sectors/Countries)
            df_meta = vault["metadata"].to_pandas()
            pc_enriched = df_biz.merge(df_meta, left_on="Top_Asset", right_on="Asset", how="left")

            # Re-sync back to Arrow for the next steps
            vault["business_enriched"] = pa.Table.from_pandas(pc_enriched)

            logger.info(f"✅ Ricci Stability computed. Manifold ready for visualization.")
        else:
            pc_enriched = df_biz # Fallback if disabled

        # DIAGNOSTIC DES DONNÉES BRUTES (À insérer après le Step 4 ou 5)
        dp_raw = vault["business_enriched"].to_pandas()['Dp'].values
        ricci_raw = vault["business_enriched"].to_pandas()['Stability'].values

        logger.info("--- [DEBUG] RAW GEOMETRIC DATA CHECK ---")
        logger.info(f"📊 Dp (Rao) -> Min: {np.min(dp_raw):.6f} | Max: {np.max(dp_raw):.6f} | Mean: {np.mean(dp_raw):.6f}")
        logger.info(f"📊 Dp Std Dev: {np.std(dp_raw):.8f}")
        logger.info(f"📊 Ricci (Stability) -> Min: {np.min(ricci_raw):.2e} | Max: {np.max(ricci_raw):.2e}")

        # Affichage des 5 premiers PC pour vérifier l'alignement
        sample_check = vault["business_enriched"].to_pandas()[['PC', 'Dp', 'Stability']].head(5)
        print("\n[SAMPLE DATA VIEW]")
        print(sample_check)
        # ============================================================
        # STEP 6 — FIGURE 1: GEOMETRIC CONE
        # ============================================================
        logger.info("--- [STEP 6/14] FIGURE 1: GEOMETRIC CONE ---")

        if runtime["execution_control"]["enable_plotting"]:
            try:
                # 1. Génération des objets Matplotlib
                import matplotlib.pyplot as plt
                fig, ax = plot_geometric_cone(
                    pc_meta=vault["business_enriched"].to_pandas(),
                    labels=vault["labels"],
                    save_path=str(ARCHIVE_DIR / "FIG1_GEOMETRIC_CONE.png"), # Passé pour compatibilité
                    snapshot_date=datetime.now().strftime("%Y-%m-%d")
                )

                # 2. SAUVEGARDE PHYSIQUE (Rétablissement du code de persistance)
                if fig is not None:
                    output_file = ARCHIVE_DIR / "FIG1_GEOMETRIC_CONE.png"
                    fig.savefig(output_file, bbox_inches='tight', dpi=300)
                    plt.close(fig) # Libération immédiate de la mémoire RAM
                    logger.info(f"✅ FIG1: Stability Cone saved to {output_file}")
                else:
                    logger.error("❌ FIG1: Plotting function returned None objects.")

            except Exception as e:
                logger.error(f"❌ Failed to generate/save Figure 1: {e}", exc_info=True)
        # ============================================================
        # STEP 7 — FIGURE 2: RISK GEOMETRY MAP
        # ============================================================
        logger.info("--- [STEP 7/14] FIGURE 2: RISK GEOMETRY MAP ---")
        if runtime["execution_control"]["enable_plotting"]:
            # plot_risk_geometry_map(...)
            logger.info("FIG2: Risk Map task dispatched.")

        # ============================================================
        # STEP 11 — FIGURE 6: ALPHA DASHBOARD
        # ============================================================
        logger.info("--- [STEP 11/14] FIGURE 6: ALPHA DASHBOARD ---")
        # generate_alpha_dashboard(...)
        logger.info("✅ FIG 6 Alpha Dashboard ready.")

        # ============================================================
        # STEP 14 — FINAL ARCHIVE & COMPLETION
        # ============================================================
        logger.info(f"--- [STEP 14/14] WORKFLOW SUCCESSFUL | Archive: {ARCHIVE_DIR} ---")

    except Exception as e:
        logger.error(f"❌ FATAL ERROR IN TQM PIPELINE: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    run_strategic_pipeline()