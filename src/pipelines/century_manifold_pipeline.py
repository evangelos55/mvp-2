import pandas as pd
import numpy as np
import logging
import os
import sys
import json
from datetime import datetime

# =================================================================
# SECTION 1: DYNAMIC PATH RESOLUTION & ENVIRONMENT SETUP
# =================================================================
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(PIPELINE_DIR, "../../"))
SRC_DIR = os.path.abspath(os.path.join(PIPELINE_DIR, "../"))

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# =================================================================
# SECTION 2: PRODUCTION MODULE IMPORTS
# =================================================================
try:
    from data_factory.pca_engine import run_full_pca_analysis
    from manifold_geometry import compute_rolling_matrices, compute_ricci_diagonal
    from signal_analysis import compute_topological_survival_score, compute_papadopoulos_distance
    from indicators import detect_regime_shift, compute_flash_condition_index
    import gold_model as gm
    MODULES_OK = True
except ImportError as e:
    print(f"❌ Error: Core production modules missing in {SRC_DIR}. Details: {e}")
    MODULES_OK = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s : %(message)s')
logger = logging.getLogger(__name__)

# =================================================================
# SECTION 3: MASTER ORCHESTRATION PIPELINE
# =================================================================
class CenturyManifoldPipeline:
    def __init__(self, config_path="config/universes/euro_alternative_100.json"):
        self.config_path = config_path
        self.output_dir = "data/processed"
        os.makedirs(self.output_dir, exist_ok=True)
        
        try:
            with open(self.config_path, 'r') as f:
                self.config = json.load(f)
            logger.info(f"✅ Config Loaded: {self.config.get('universe_metadata', {}).get('name', 'Unknown')}")
        except Exception as e:
            logger.error(f"💥 Config Load Failure: {e}")
            self.config = {}

    def run_stage_5_industrial_export(self, dates, matrices, df_latent, results_macro):
        """
        STAGE 5: Génération de geometry_data.csv (Contrat d'Interface).
        Agnostique à la dimension, intègre Ricci, Gold et FCI.
        """
        logger.info(f"🏭 [STAGE 5] Exporting Geometric Interface (Dim: {df_latent.shape[1]})...")
        
        # 1. FCI Dynamique
        fci_series = compute_flash_condition_index(df_latent)
        
        # 2. Tomographie de Ricci & Scanner de Fissures
        ricci_stats = []
        for M in matrices:
            diag = compute_ricci_diagonal(M)
            ricci_stats.append({
                'ricci_mean': np.mean(diag),
                'ricci_min': np.min(diag),
                'critical_pc': np.argmin(diag) + 1
            })
        df_ricci = pd.DataFrame(ricci_stats, index=dates)

        # 3. Modèle de l'Or Géométrique
        gold_fair_values = []
        for tss in results_macro['tss_score']:
            # Calibration sur l'altitude de survie (TSS)
            gold_fair_values.append(3300 * (1 / (tss + 0.1))) 

        # 4. Consolidation du Contrat d'Interface
        final_df = pd.DataFrame(index=dates)
        final_df['TSS_Global'] = results_macro['tss_score']
        final_df['Dp_Global'] = results_macro['papadopoulos_dist']
        final_df['FCI_Dynamic'] = fci_series
        final_df['Ricci_Mean'] = df_ricci['ricci_mean']
        final_df['Ricci_Min'] = df_ricci['ricci_min']
        final_df['Critical_PC_Index'] = df_ricci['critical_pc']
        final_df['Gold_Geometric_Price'] = gold_fair_values

        # 5. Export pour Rust / NLP / Visualizers
        output_file = os.path.join(self.output_dir, "geometry_data.csv")
        final_df.to_csv(output_file)
        logger.info(f"✅ geometry_data.csv généré avec succès dans {self.output_dir}")
        return final_df

    def run_full_pipeline(self, input_csv="data/raw/euro_pilot_100.csv"):
        if not MODULES_OK:
            logger.critical("Aborting: Essential modules missing.")
            return

        run_ts = datetime.now().strftime("%Y%m%d_%H%M")
        logger.info(f"--- STARTING CENTURY MANIFOLD RUN: {run_ts} ---")

        try:
            # STAGE 1: PCA Dynamique (Pas de paramètre target_dim forcé)
            df_latent, pca_metadata = run_full_pca_analysis(input_csv)
            logger.info(f"🌀 Manifold Dimension Detected: {pca_metadata['dims']}")

            # STAGE 2: Matrices de Corrélation SPD (Fenêtre de 21 jours)
            dates, matrices = compute_rolling_matrices(df_latent, window=21)

            # STAGE 3: Métriques Macro (TSS / Dp)
            dp_values = compute_papadopoulos_distance(matrices)
            tss_values = compute_topological_survival_score(matrices)

            results_macro = pd.DataFrame({
                'papadopoulos_dist': dp_values,
                'tss_score': tss_values
            }, index=dates)

            # STAGE 4: Détection de Regime Shift ( Riemannian Velocity)
            tss_velocity = results_macro['tss_score'].diff().fillna(0)
            results_macro['regime_shift_alert'] = detect_regime_shift(tss_velocity)

            # STAGE 5: Export Industriel (Contrat d'Interface)
            self.run_stage_5_industrial_export(dates, matrices, df_latent, results_macro)

            logger.info("======================================================")
            logger.info(f"✅ PIPELINE SUCCESSFUL: {len(dates)} days processed.")
            logger.info("======================================================")

        except Exception as e:
            logger.critical(f"💥 Pipeline Failure: {str(e)}", exc_info=True)

if __name__ == "__main__":
    pipeline = CenturyManifoldPipeline()
    pipeline.run_full_pipeline()