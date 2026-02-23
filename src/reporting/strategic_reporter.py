import sys
import logging
from pathlib import Path
from datetime import datetime

import pyarrow.csv as pv
import pandas as pd
import json
import os

import matplotlib.pyplot as plt
import numpy as np


# Setup Path & Logger
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
logger = logging.getLogger("StrategicReporter")
from src.reporting.alpha_engine import AlphaGeometricEngine

class StrategicReporter:
    def __init__(self, universe_id="euro_alternative_100"):
        self.universe_id = universe_id

        # Define the source directory for processed data (Arrow/Atlas)
        self.processed_dir = PROJECT_ROOT / "data" / "processed" / universe_id  # FIX: Now assigned to the object

        # Define the output directory for reports
        self.report_dir = PROJECT_ROOT / "reports" / universe_id
        self.report_dir.mkdir(parents=True, exist_ok=True)

        # Central Storage
        self.vault = {}

        # FIX: Instantiate the engine here so it's accessible via self.alpha_engine
        self.alpha_engine = AlphaGeometricEngine()

        # Log clearly shows where the data is coming from
        logger.info(f"📂 Reporter initialized. Data source: {self.processed_dir}")
        # --- ORCHESTRATEUR PRINCIPAL (Le Workflow de 50 lignes) ---
    def run_full_report(self):
        try:
            logger.info(f"🚀 EXECUTION PIPELINE 14-STEPS: {self.universe_id}")

            # Phase 1: Data (1-4)
            self._step_1_arrow_load()
            self._step_2_sync_time()
            self._step_3_map_entities()
            self._step_4_validate_integrity()

            # Phase 2: Compute (5)
            self._step_5_compute_geometric_torsion()

            # Phase 3: Viz (6-11)
            self._step_6_viz_geometric_cone()
            self._step_7_viz_risk_geometry_map() # <-- Le point de blocage
            self._step_8_viz_sector_heatmaps()
            self._step_9_viz_systemic_stress()
            self._step_10_viz_correlation_nodes()
            self._step_11_viz_alpha_dashboard()

            # Phase 4: Delivery (12-14)
            self._step_12_generate_markdown()
            self._step_13_export_pdf_report()
            self._step_14_finalize_report()

            logger.info("🏆 PIPELINE PHASE 3 SUCCESSFUL")
            return True
        except Exception as e:
            logger.error(f"❌ PIPELINE FAILURE at Step: {e}", exc_info=True)
            return False

    # --- IMPLEMENTATION DES METHODES (Délégation) ---

    # --- [STEPS 1-4] DATA LAYER ---
    def _step_1_arrow_load(self):
        """[STEP 1] DYNAMIC DATA INGESTION"""

        logger.info(f"--- [STEP 1] LOADING LATEST DATA & PROFILES ---")

        try:
            # 1. Chargement du Profile Business (Généré en Phase 2)
            profile_path = self.processed_dir.parent / "pc_business_profile.csv"
            if not profile_path.exists():
                raise FileNotFoundError(f"Missing business profile at {profile_path}")
            self.vault["pc_profile"] = pd.read_csv(profile_path)

            # 2. Recherche de l'Atlas et de la PCA (Latest timestamp)
            atlas_files = list(self.processed_dir.glob("geometry_atlas_*.json"))
            factors_files = list(self.processed_dir.glob("pca_factors_*.csv"))
            loadings_files = list(self.processed_dir.glob("pca_loadings_*.csv"))

            if not atlas_files or not factors_files:
                raise FileNotFoundError(f"No data files found in {self.processed_dir}")

            latest_atlas = max(atlas_files, key=os.path.getmtime)
            latest_factors = max(factors_files, key=os.path.getmtime)
            latest_loadings = max(loadings_files, key=os.path.getmtime)

            # 3. Ingestion dans le Vault
            with open(latest_atlas, 'r') as f:
                self.vault["atlas"] = json.load(f)

            self.vault["pca_factors"] = pv.read_csv(latest_factors).to_pandas()
            self.vault["pca_loadings"] = pv.read_csv(latest_loadings).to_pandas()

            logger.info(f"✅ Vault Sync Success: Using {latest_atlas.name}")
        except Exception as e:
            logger.error(f"💥 Step 1 Ingestion Failure: {str(e)}")
            raise e

    def _step_2_sync_time(self):
        """
        [STEP 2] TEMPORAL ALIGNMENT
        Ensures that the PCA factors and returns share the same time index.
        """
        logger.info("--- [STEP 2] SYNCING TEMPORAL COORDINATES ---")

        try:
            # On récupère les facteurs (les coordonnées dans le temps)
            factors = self.vault["pca_factors"]

            if 'Date' in factors.columns:
                # On s'assure que la date est au bon format pour les calculs de torsion
                factors['Date'] = pd.to_datetime(factors['Date'])
                # RE-INJECTION : On s'assure que le Vault contient le DataFrame avec les dates typées
                self.vault["pca_factors"] = factors

                self.vault["start_date"] = factors['Date'].min().strftime('%Y-%m-%d')
                self.vault["end_date"] = factors['Date'].max().strftime('%Y-%m-%d')

                logger.info(f"✅ Time Horizon synced: {self.vault['start_date']} to {self.vault['end_date']}")
            else:
                logger.warning("⚠️ No Date column found in factors. Using index-based alignment.")

        except Exception as e:
            logger.error(f"💥 Step 2 Sync Failure: {str(e)}")
            raise e

    def _step_3_map_entities(self):
        """[STEP 3] MAPPING GEOMETRIC ENTITIES"""
        logger.info("--- [STEP 3] LINKING PC TO BUSINESS GROUPS ---")

        # On utilise le profil chargé à l'étape 1 pour mapper PC -> Secteur
        df_prof = self.vault["pc_profile"]
        self.vault["pc_to_group"] = dict(zip(df_prof['PC'], df_prof['Business_Group']))

        # Labels pour les graphiques
        self.vault["labels"] = self.vault["atlas"].get("labels", {})
        logger.info(f"✅ Step 3: Mapped {len(self.vault['pc_to_group'])} dimensions.")

    def _step_4_validate_integrity(self):
        """
        [STEP 4] GEOMETRIC INTEGRITY & SYSTEMIC ENTROPY.
        - Extracts TSS scores from the Atlas for macro relief.
        - Computes Shannon Entropy via AlphaEngine to pilot the cone's apex aspiration.
        - Comments in English as requested.
        """
        logger.info("--- [STEP 4] EXTRACTING TSS RELIEF & SYSTEMIC ENTROPY ---")

        try:
            # 1. Macro Analysis: Extraction of TSS scores from the Atlas (Phase 2)
            # These scores represent the 'relief' or intensity of each sector.
            atlas = self.vault.get("atlas")
            if not atlas:
                raise ValueError("Geometric Atlas missing from Vault. Check Phase 2 outputs.")

            self.vault["sector_tss"] = {}
            for key, data in atlas.items():
                if isinstance(data, dict) and "metrics" in data:
                    # Convert to percentage for reporting clarity (e.g., 0.261 -> 26.10%)
                    self.vault["sector_tss"][key] = data["metrics"].get("tss_score", 0.0) * 100

            # 2. Micro Analysis: Calculating Systemic Entropy (Shannon)
            # The Shannon Entropy acts as the 'pilot' for the cone coordinates in Step 5.
            # Low Entropy = System concentration = Aspiration toward the apex (r -> 0).
            factors_df = self.vault.get("pca_factors")

            # Delegating the calculus to the AlphaEngine to keep the orchestrator agnostic
            self.vault["system_entropy"] = self.alpha_engine.compute_shannon_entropy(factors_df)

# 3. Logging results for the audit trail
            max_tss = max(self.vault["sector_tss"].values()) if self.vault["sector_tss"] else 0
            logger.info(f"✅ Step 4: Systemic Entropy calculated: {self.vault['system_entropy']:.4f}")
            logger.info(f"✅ Step 4: Relief hierarchy ready. Max intensity: {max_tss:.2f}%")

        except Exception as e:
            logger.error(f"💥 Step 4 Failure: {str(e)}")
            raise e
    def _step_5_compute_geometric_torsion(self):
        """[STEP 5] GEOMETRIC TORSION - English Comments"""
        logger.info("--- [STEP 5] EXECUTING GEOMETRIC TORSION ---")
        try:
            # 1. Extraction with explicit conversion to avoid ChunkedArray errors
            factors_df = self.vault["pca_factors"].copy()
            loadings_df = self.vault["pca_loadings"].copy()

            # Ensure no Arrow-backed types remain for the matrix math
            factors_df = factors_df.convert_dtypes()
            loadings_df = loadings_df.convert_dtypes()

            # 2. Call Engine
            results = self.alpha_engine.execute_alpha_pipeline(
                factors_df=factors_df,
                loadings_df=loadings_df,
                sector_tss=self.vault["sector_tss"],
                pc_to_group=self.vault["pc_to_group"]
            )

            if results is None:
                raise ValueError("Alpha Engine returned None. Check internal engine logs.")

            # 3. Store results
            self.vault.update(results)
            logger.info("✅ Step 5: Torsion completed successfully.")

        except Exception as e:
            logger.error(f"💥 Step 5 Torsion Failure: {str(e)}")
            raise e
    def _step_6_viz_geometric_cone(self):
        """
            [STEP 6] FIGURE 1 — Cone Matrix (Markdown Table)
            """
        from src.reporting.cone_table import generate_cone_matrix_table

        logger.info("--- [STEP 6] BUILDING FIGURE 1 — CONE MATRIX TABLE ---")

        metrics_df = self.vault["metrics"]
        pc_profile = self.vault["pc_profile"]
        sector_tss = self.vault["sector_tss"]

        # ------------------------------------------------------------
        # 🔥 CRITICAL FIX: enrich metrics with Sector for Figure 2
        # ------------------------------------------------------------
        metrics_df = metrics_df.merge(
            pc_profile[["PC", "Business_Group"]],
            on="PC",
            how="left"
        ).rename(columns={"Business_Group": "Sector"})

        # Reinjection dans le Vault pour Step 7
        self.vault["metrics"] = metrics_df

        # ------------------------------------------------------------
        # 1. Build Markdown table (Figure 1)
        # ------------------------------------------------------------
        md_table = generate_cone_matrix_table(
            pc_meta=metrics_df,
            pc_business_profile=pc_profile,
            sector_tss=sector_tss,
            top_n=60
        )

        # 2. Save to file
        output_path = self.report_dir / "fig1_cone_matrix.md"
        with open(output_path, "w") as f:
            f.write(md_table)

        # 3. Store in Vault for Step 12 (Markdown assembly)
        self.vault["fig1_markdown"] = md_table

        logger.info(f"✅ FIG1: Cone Matrix table generated at {output_path}")

    def _step_7_viz_risk_geometry_map(self):
        from src.viz.risk_map import plot_risk_geometry_map

        # 1. Build proper label dictionary
        labels = {
            "sectors": {},       # sector → color
            "continents": {},    # continent → marker
            "titles": {
                "fig2": "Risk Geometry Map"
            }
        }

        # Minimal viable defaults
        # (Tu pourras enrichir plus tard)
        unique_sectors = self.vault["pc_profile"]["Business_Group"].unique()
        palette = plt.cm.tab20(np.linspace(0, 1, len(unique_sectors)))

        for sector, color in zip(unique_sectors, palette):
            labels["sectors"][sector] = color

        # continents (placeholder)
        labels["continents"] = {
            "EU": "o",
            "US": "s",
            "ASIA": "D",
            "Unknown": "o"
        }

        # 2. Call the risk map
        plot_risk_geometry_map(
            pc_meta=self.vault["metrics"],
            contagion_matrix=self.vault["contagion_matrix"],
            labels=labels,
            save_path=self.report_dir / "fig2_risk_map.png"
        )


    def _step_8_viz_sector_heatmaps(self): pass
    def _step_9_viz_systemic_stress(self): pass
    def _step_10_viz_correlation_nodes(self): pass
    def _step_11_viz_alpha_dashboard(self): pass
    def _step_12_generate_markdown(self): pass
    def _step_13_export_pdf_report(self): pass

    def _step_14_finalize_report(self):
        """
        [STEP 14] REPORT FINALIZATION
        Performs a global integrity check on generated assets and cleans up the Vault.
        """
        logger.info("--- [STEP 14] FINALIZING PAPER 3 REPORT ---")

        try:
            # 1. Validation of generated assets
            # We check if the core figures (Cone and Risk Map) were successfully archived
            expected_files = ["fig1_cone.png", "fig2_risk_map.png"]
            missing_files = []

            for file_name in expected_files:
                file_path = self.report_dir / file_name
                if not file_path.exists():
                    missing_files.append(file_name)

            if missing_files:
                logger.warning(f"⚠️ Warning: Some figures were not found: {', '.join(missing_files)}")
            else:
                logger.info(f"✅ All {len(expected_files)} primary figures validated in {self.report_dir}")

            # 2. Memory Cleanup
            # Clearing the Vault to free up RAM after the 93-dimension calculus
            self.vault.clear()

            # 3. Final Log Output
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"🏆 [SUCCESS] Report Generation Completed at {timestamp}")
            print(f"\n✨ STRATEGIC REPORT READY: {self.report_dir}\n")

        except Exception as e:
            logger.error(f"💥 Step 14 Finalization Failure: {str(e)}")
            raise e

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    StrategicReporter().run_full_report()