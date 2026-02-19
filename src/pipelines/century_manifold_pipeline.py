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

    def run_stage_1_5_business_profiling(self, df_loadings):
        """
        STAGE 1.5: Génération dynamique du pc_business_profile.csv.
        Mappe les PC du run actuel aux secteurs du pilote définis dans le JSON.
        """
        logger.info("🛠️ [STAGE 1.5] Generating Dynamic PC Business Profile...")
        
        ticker_to_group = {}
        for group_name, tickers in self.config.get('tickers', {}).items():
            for t in tickers:
                ticker_to_group[t] = group_name

        pc_profile_list = []
        for pc_col in df_loadings.columns:
            top_assets = df_loadings[pc_col].abs().nlargest(5).index
            groups = [ticker_to_group.get(asset, "Unknown") for asset in top_assets]
            dominant_group = pd.Series(groups).mode()[0]
            
            pc_profile_list.append({
                "PC": pc_col,
                "Business_Group": dominant_group,
                "Top_Asset": top_assets[0]
            })

        df_profile = pd.DataFrame(pc_profile_list)
        profile_path = os.path.join(self.output_dir, "pc_business_profile.csv")
        df_profile.to_csv(profile_path, index=False)
        logger.info(f"✅ PC Business Profile saved for Reporting: {profile_path}")
        return df_profile

    def run_stage_5_industrial_export(self, dates, matrices, df_latent, results_macro, pc_profile):
        """
        STAGE 5: Génération de geometry_data.csv (Contrat d'Interface).
        """
        logger.info(f"🏭 [STAGE 5] Exporting Geometric Interface (Dim: {df_latent.shape[1]})...")
        
        fci_series = compute_flash_condition_index(df_latent)
        
        ricci_stats = []
        for M in matrices:
            diag = compute_ricci_diagonal(M)
            ricci_stats.append({
                'ricci_mean': np.mean(diag),
                'ricci_min': np.min(diag),
                'critical_pc': np.argmin(diag) + 1
            })
        df_ricci = pd.DataFrame(ricci_stats, index=dates)

        final_df = pd.DataFrame(index=dates)
        final_df['TSS_Global'] = results_macro['tss_score']
        final_df['Dp_Global'] = results_macro['papadopoulos_dist']
        final_df['FCI_Dynamic'] = fci_series
        final_df['Ricci_Mean'] = df_ricci['ricci_mean']
        final_df['Ricci_Min'] = df_ricci['ricci_min']
        final_df['Critical_PC_Index'] = df_ricci['critical_pc']
        
        # TSS SECTORIELS (Analyse par Pilote)
        business_groups = pc_profile['Business_Group'].unique()
        for group in business_groups:
            if group == "Unknown": continue
            pc_indices = pc_profile[pc_profile['Business_Group'] == group].index.tolist()
            if pc_indices:
                sector_tss = []
                for M in matrices:
                    sub_diag = compute_ricci_diagonal(M)[pc_indices]
                    sector_tss.append(np.mean(sub_diag > -0.5)) 
                final_df[f'TSS_{group}'] = sector_tss

        final_df['Gold_Geometric_Price'] = 3300 * (1 / (final_df['TSS_Global'] + 0.1))

        output_file = os.path.join(self.output_dir, "geometry_data.csv")
        final_df.to_csv(output_file)
        logger.info(f"✅ geometry_data.csv généré dans {self.output_dir}")
        return final_df

    def run_full_pipeline(self, input_csv="data/raw/euro_pilot_100.csv"):
        if not MODULES_OK:
            logger.critical("Aborting: Essential modules missing.")
            return

        run_ts = datetime.now().strftime("%Y%m%d_%H%M")
        logger.info(f"--- STARTING CENTURY MANIFOLD RUN: {run_ts} ---")

        try:
            # STAGE 1: PCA Dynamique avec gestion d'unpacking
            pca_out = run_full_pca_analysis(input_csv)
            
            if len(pca_out) == 3:
                df_latent, df_loadings, pca_metadata = pca_out
            else:
                df_latent, pca_metadata = pca_out
                # Fallback: On charge les loadings depuis le disque s'ils manquent au return
                df_loadings = pd.read_csv("data/reference/pca_loadings.csv", index_col=0)
                logger.warning("⚠️ PCA engine returned 2 values. Loading df_loadings from reference disk.")

            logger.info(f"🌀 Manifold Dimension Detected: {pca_metadata['dims']}")

            # STAGE 1.5: Business Profiling
            pc_profile = self.run_stage_1_5_business_profiling(df_loadings)

            # STAGE 2: Matrices de Corrélation SPD
            dates, matrices = compute_rolling_matrices(df_latent, window=21)

            # STAGE 3: Métriques Macro (TSS / Dp)
            dp_values = compute_papadopoulos_distance(matrices)
            tss_values = compute_topological_survival_score(matrices)

            results_macro = pd.DataFrame({
                'papadopoulos_dist': dp_values,
                'tss_score': tss_values
            }, index=dates)

            # STAGE 5: Export avec Intelligence Business
            self.run_stage_5_industrial_export(dates, matrices, df_latent, results_macro, pc_profile)

            logger.info("======================================================")
            logger.info(f"✅ PIPELINE SUCCESSFUL.")
            logger.info("======================================================")

        except Exception as e:
            logger.critical(f"💥 Pipeline Failure: {str(e)}", exc_info=True)

if __name__ == "__main__":
    pipeline = CenturyManifoldPipeline()
    pipeline.run_full_pipeline()