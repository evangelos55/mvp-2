import pandas as pd
import numpy as np
import logging
import os
import sys
import json
from datetime import datetime
from jsonschema import validate, ValidationError

# =================================================================
# SECTION 1: DYNAMIC PATH RESOLUTION & ENVIRONMENT SETUP
# =================================================================
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(PIPELINE_DIR, "../../"))
SRC_DIR = os.path.abspath(os.path.join(PIPELINE_DIR, "../"))
SCHEMA_DIR = os.path.join(ROOT_DIR, "config/schema")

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
# SECTION 3: ZERO-TRUST VALIDATION UTILITIES
# =================================================================

def load_schema(name):
    path = os.path.join(SCHEMA_DIR, name)
    with open(path, "r") as f:
        return json.load(f)

def validate_csv(csv_path, schema_name, dq_report):
    schema = load_schema(schema_name)
    df = pd.read_csv(csv_path)

    for idx, row in df.iterrows():
        try:
            validate(instance=row.to_dict(), schema=schema)
        except ValidationError as e:
            dq_report["errors"].append({
                "file": csv_path,
                "row": int(idx),
                "error": e.message
            })
            raise ValueError(f"Schema validation failed for {csv_path}: {e.message}")

    dq_report["validated"].append(csv_path)
    logger.info(f"🔒 Schema validation OK: {csv_path}")

def validate_df(df, schema_name, dq_report):
    schema = load_schema(schema_name)
    for idx, row in df.iterrows():
        try:
            validate(instance=row.to_dict(), schema=schema)
        except ValidationError as e:
            dq_report["errors"].append({
                "file": "internal_dataframe",
                "row": int(idx),
                "error": e.message
            })
            raise ValueError(f"Internal DF schema validation failed: {e.message}")

    dq_report["validated"].append(f"internal_df:{schema_name}")
    logger.info(f"🔒 Internal DF validated against schema: {schema_name}")

# =================================================================
# SECTION 4: MASTER ORCHESTRATION PIPELINE
# =================================================================
class CenturyManifoldPipeline:
    def __init__(self, config_path="config/universes/euro_alternative_100.json"):
        self.config_path = config_path
        self.output_dir = "data/processed"
        os.makedirs(self.output_dir, exist_ok=True)

        self.data_quality_report = {
            "validated": [],
            "errors": [],
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            with open(self.config_path, 'r') as f:
                self.config = json.load(f)
            logger.info(f"✅ Config Loaded: {self.config.get('universe_metadata', {}).get('name', 'Unknown')}")
        except Exception as e:
            logger.error(f"💥 Config Load Failure: {e}")
            self.config = {}

    # -------------------------------------------------------------
    # STAGE 1.5 — BUSINESS PROFILING
    # -------------------------------------------------------------
    def run_stage_1_5_business_profiling(self, df_loadings):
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

        # ZERO-TRUST VALIDATION
        validate_csv(profile_path, "pc_business_profile_schema.json", self.data_quality_report)

        logger.info(f"✅ PC Business Profile saved and validated: {profile_path}")
        return df_profile

    # -------------------------------------------------------------
    # STAGE 5 — GEOMETRY EXPORT
    # -------------------------------------------------------------
    def run_stage_5_industrial_export(self, dates, matrices, df_latent, results_macro, pc_profile):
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

        # ZERO-TRUST VALIDATION OF INTERNAL DF
        validate_df(final_df.reset_index(), "geometry_data_schema.json", self.data_quality_report)

        output_file = os.path.join(self.output_dir, "geometry_data.csv")
        final_df.to_csv(output_file)

        # ZERO-TRUST VALIDATION OF EXPORTED CSV
        validate_csv(output_file, "geometry_data_schema.json", self.data_quality_report)

        logger.info(f"✅ geometry_data.csv generated and validated: {output_file}")
        return final_df

    # -------------------------------------------------------------
    # FULL PIPELINE
    # -------------------------------------------------------------
    def run_full_pipeline(self, input_csv="data/raw/euro_pilot_100.csv"):
        if not MODULES_OK:
            logger.critical("Aborting: Essential modules missing.")
            return

        run_ts = datetime.now().strftime("%Y%m%d_%H%M")
        logger.info(f"--- STARTING CENTURY MANIFOLD RUN: {run_ts} ---")

        try:
            # STAGE 1: PCA
            pca_out = run_full_pca_analysis(input_csv)
            
            if len(pca_out) == 3:
                df_latent, df_loadings, pca_metadata = pca_out
            else:
                df_latent, pca_metadata = pca_out
                df_loadings = pd.read_csv("data/reference/pca_loadings.csv", index_col=0)
                logger.warning("⚠️ PCA engine returned 2 values. Loaded df_loadings from disk.")

            # STAGE 1.5
            pc_profile = self.run_stage_1_5_business_profiling(df_loadings)

            # STAGE 2: SPD MATRICES
            dates, matrices = compute_rolling_matrices(df_latent, window=21)

            # STAGE 3: MACRO METRICS
            dp_values = compute_papadopoulos_distance(matrices)
            tss_values = compute_topological_survival_score(matrices)

            results_macro = pd.DataFrame({
                'papadopoulos_dist': dp_values,
                'tss_score': tss_values
            }, index=dates)

            # STAGE 5
            self.run_stage_5_industrial_export(dates, matrices, df_latent, results_macro, pc_profile)

            # SAVE DATA QUALITY REPORT
            dq_path = os.path.join(self.output_dir, "data_quality_report.json")
            with open(dq_path, "w") as f:
                json.dump(self.data_quality_report, f, indent=4)

            logger.info("======================================================")
            logger.info(f"📊 DATA QUALITY REPORT SAVED: {dq_path}")
            logger.info(f"✅ PIPELINE SUCCESSFUL.")
            logger.info("======================================================")

        except Exception as e:
            logger.critical(f"💥 Pipeline Failure: {str(e)}", exc_info=True)

# =================================================================
# ENTRY POINT
# =================================================================
if __name__ == "__main__":
    pipeline = CenturyManifoldPipeline()
    pipeline.run_full_pipeline()
