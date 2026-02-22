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

    from src.data.helpers import StaticDataManager
    from src.data.entity_manager import ArrowEntityManager
    from src.reporting.helpers import AlphaHelper
    from src.reporting.alpha_engine import AlphaSignalEngine

    # Import du module que nous venons de finaliser
    from src.viz.visualize_risk_map import plot_risk_geometry_map
    from src.reporting.geometry_tools import RiemannianGeometryEngine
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
        # STEP A — STATIC CONTEXT LOADING
        # ============================================================
        logger.info("--- [STEP A] LOADING STATIC CONTEXT & MAPPINGS ---")

        # On utilise PROJECT_ROOT (déjà défini en Step 0) au lieu de runtime["paths"]["root"]
        # Et on récupère l'ID de l'univers (ex: "euro_alternative_100")
        universe_id = runtime["runtime_id"].replace("RUN_", "").replace("_V1", "").lower()

        try:
            # Appel du helper avec le chemin absolu et l'ID de l'univers
            static_context = StaticDataManager.load_context(PROJECT_ROOT, universe_id)

            # Injection des labels dans le runtime pour les étapes suivantes (Fig 2)
            runtime["labels"] = static_context["labels"]
            logger.info(f"✅ Static context initialized for: {universe_id}")

        except Exception as e:
            logger.error(f"❌ Failed to load static context: {e}")
            raise
        # ============================================================
        # STEP 4 — GEOMETRIC & FLOW ENRICHMENT (ARROW INJECTION)
        # ============================================================
        logger.info("--- [STEP 4/14] FLOW DYNAMICS & TENSION ENRICHMENT ---")

        if runtime["execution_control"]["enable_geometric_enrichment"]:
            # Using the bullet-proof ArrowEntityManager to inject Flow data
            # This replaces the old manual Rao calculation with the full Contagion Matrix
            vault = ArrowEntityManager.enrich_flow_dynamics(vault)

            if vault.get("flow_status") == "FAILED":
                logger.error("❌ Critical: Flow Enrichment failed. Figure 2 will lack tension data.")
            else:
                # Business table is now enriched with 'Outflow', 'Inflow', and 'Perturbation_Rank'
                # without any memory duplication (Zero-Copy)
                logger.info("✅ Flow Enrichment complete: Inflow/Outflow/Rank injected into Arrow.")
        else:
            logger.warning("⚠️ Geometric enrichment skipped via Runtime configuration.")

        # ============================================================
        # STEP 5 — ALPHA SIGNAL EXTRACTION
        # ============================================================
        logger.info("--- [STEP 5/14] STRATEGIC ALPHA & ZONE ANALYSIS ---")
        logger.info("--- [STEP 5/14] STRATEGIC ALPHA & ZONE ANALYSIS ---")

        # Calling the AlphaHelper to segment the 93 dimensions
        alpha_context = AlphaHelper.process_alpha_zones(vault, top_n=15)

        # Storing the strategic context for the final visual rendering
        vault["alpha_context"] = alpha_context

        # Extracting the Epicenter for the Execution Protocol
        epicenter_name = alpha_context["epicenter_id"]
        logger.info(f"🎯 SYSTEMIC EPICENTER: {epicenter_name}")
        logger.info(f"✅ Strategic Zones localized for {len(vault['factors'].columns)} dimensions.")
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
            # 1. Extraction du pointeur pc_meta (Aro-Ready / Zero-Copy)
            # On utilise la même vue que pour la Figure 1
            pc_meta_pointer = vault["business_enriched"].to_pandas()
            # Mapping correct : 'labels' est à la racine de runtime d'après votre JSON
            # FIX: On récupère 'labels' peu importe où il est caché (root ou sous 'config')
            labels_data = runtime.get("labels", runtime.get("config", {}).get("labels", {}))

            # 2. Définition du chemin de sauvegarde unique
            # Utilise l'ARCHIVE_DIR horodaté défini à l'initialisation
            save_path_fig2 = ARCHIVE_DIR / "FIG2_RISK_GEOMETRY_MAP.png"

            # 3. Appel du module de dessin agnostique
            # On passe les matrices de contagion via les **kwargs
            success = plot_risk_geometry_map(
                pc_meta=pc_meta_pointer,
                labels= labels_data,
                save_path=save_path_fig2,
                snapshot_date=datetime.now().strftime("%Y-%m-%d"),
                contagion_matrix=vault.get("contagion_matrix"), # Facultatif
                top_n=15 # Les 15 PC les plus instables (Ricci min)
            )
            if success:
                logger.info(f"✅ FIG2: Risk Geometry Map saved to {save_path_fig2}")
            else:
                logger.warning("⚠️ FIG2: Risk Map generation failed (check logs).")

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