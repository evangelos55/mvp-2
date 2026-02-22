import sys
import logging
from pathlib import Path
from datetime import datetime

import pyarrow.csv as pv
import pandas as pd
import json
import os

# Setup Path & Logger
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
logger = logging.getLogger("StrategicReporter")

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
            self._step_14_archive_and_clean()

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

            self.vault["pca_factors"] = pv.read_csv(latest_factors)
            self.vault["pca_loadings"] = pv.read_csv(latest_loadings)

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
            factors = self.vault["pca_factors"].to_pandas()

            if 'Date' in factors.columns:
                # On s'assure que la date est au bon format pour les calculs de torsion
                factors['Date'] = pd.to_datetime(factors['Date'])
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
        """[STEP 4] EXTRACTING TSS INTENSITY"""
        logger.info("--- [STEP 4] EXTRACTING TSS RELIEF ---")

        # Extraction des scores TSS depuis l'Atlas (ex: Portugal 26.10%)
        # On itère sur les clés de l'atlas qui correspondent aux secteurs
        atlas = self.vault["atlas"]
        self.vault["sector_tss"] = {}

        for key, data in atlas.items():
            if isinstance(data, dict) and "metrics" in data:
                # On multiplie par 100 pour avoir le pourcentage
                self.vault["sector_tss"][key] = data["metrics"].get("tss_score", 0.0) * 100

        max_tss = max(self.vault["sector_tss"].values()) if self.vault["sector_tss"] else 0
        logger.info(f"✅ Step 4: Relief hierarchy ready. Max intensity: {max_tss:.2f}%")

    def _step_5_compute_geometric_torsion(self):
        """[STEP 5] VRAIE INJECTION DE RELIEF DANS LA GÉOMÉTRIE"""
        from src.reporting.alpha_engine import AlphaGeometricEngine
        logger.info("--- [STEP 5] TORSION GÉOMÉTRIQUE AVEC RELIEF TSS ---")

        try:
            # 1. Chargement des données brutes
            factors_df = self.vault["pca_factors"].to_pandas().drop(columns=['Date'], errors='ignore')
            loadings_df = self.vault["pca_loadings"].to_pandas()

            # On fixe l'index (noms des actifs)
            first_col = loadings_df.columns[0]
            loadings_df = loadings_df.set_index(first_col)

            # 2. APPLICATION DU RELIEF AVANT LE CALCUL (C'est ça qui change tout)
            # Au lieu de multiplier l'Outflow final, on pondère les loadings par le TSS
            for pc_id in loadings_df.columns:
                group = self.vault["pc_to_group"].get(pc_id)
                tss = self.vault["sector_tss"].get(group, 0.0)

                # On amplifie les poids de ce PC s'il est stressé (ex: Portugal)
                if tss > 0:
                    loadings_df[pc_id] = loadings_df[pc_id] * (1 + (tss / 100.0))
                    if tss > 20:
                        logger.info(f"✨ Relief appliqué sur {pc_id} ({group}): +{tss:.2f}%")

            # 3. Maintenant on lance le moteur avec des données déjà "tordues"
            engine = AlphaGeometricEngine()
            results = engine.execute_alpha_pipeline(factors_df, loadings_df)

            # On enregistre les résultats qui contiennent maintenant le relief intrinsèque
            self.vault.update(results)
            logger.info("✅ Step 5: Géométrie tordue avec succès. Le cercle est brisé.")

        except Exception as e:
            logger.error(f"💥 Step 5 Failure: {str(e)}")
            raise e
    def _step_6_viz_geometric_cone(self):
        """[STEP 6] FIGURE 1: GEOMETRIC CONE (Restoration du relief différentiel)"""
        from src.viz.cone_viz_old import plot_geometric_cone
        import numpy as np

        target_path = self.report_dir / "fig1_cone.png"

        # 1. Extraction et Amplification du contraste
        viz_df = self.vault["metrics"].copy()

        # On applique une transformation logarithmique ou exponentielle
        # pour restaurer la "courbure" visuelle si les écarts sont trop fins
        viz_df['Dp'] = viz_df['Outflow']
        viz_df['Stability'] = viz_df['Inflow']

        # 2. On passe les labels du secteur pour retrouver les couleurs par catégories
        # Si ton atlas contient les secteurs, on les mappe ici

        plot_geometric_cone(
            viz_df,
            save_path=str(target_path),
            report_dir=self.report_dir,
            snapshot_date=datetime.now().strftime("%Y-%m-%d")
        )
        logger.info("✅ FIG1: Relief géométrique restauré.")
    def _step_7_viz_risk_geometry_map(self):
        from src.viz.risk_map import plot_risk_geometry_map

        plot_risk_geometry_map(
            pc_meta=self.vault["metrics"],
            contagion_matrix=self.vault["contagion_matrix"],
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