import logging
import os
import json
import pandas as pd
from datetime import datetime
from pathlib import Path

# Importation des moteurs de production - Correction des noms de modules
try:
    from src.analysis.pca_engine_euro_alternative_100 import PCAWorkflow
    from src.analysis.geometry_analysis import RegionalGeometryWrapper
except ImportError:
    # Fallback pour exécution locale ou structure alternative
    from src.analysis.pca_engine_euro_alternative_100 import PCAWorkflow
    from geometry_analysis import RegionalGeometryWrapper

logger = logging.getLogger("Phase2Orchestrator")

class Phase2Orchestrator:
    def __init__(self, universe_id="euro_alternative_100"):
        self.universe_id = universe_id
        self.project_root = Path(__file__).resolve().parents[2]

        # Chemins de données
        self.interim_path = self.project_root / "data" / "interim" / universe_id / "series_nettoyees.csv"
        self.base_processed_dir = self.project_root / "data" / "processed"
        self.processed_dir = self.base_processed_dir / universe_id

        # Création du dossier processed spécifique à l'univers
        self.processed_dir.mkdir(parents=True, exist_ok=True)


    def execute_full_pipeline(self):
        logger.info(f"🚀 [PHASE 2] Starting Pipeline for {self.universe_id}...")

        if not self.interim_path.exists():
            logger.error(f"❌ Données interim manquantes : {self.interim_path}")
            return False

        try:
            # --- STEP 2a: PCA ---
            pca_engine = PCAWorkflow(self.universe_id)
            pca_success = pca_engine.run_full_pca_analysis()
            if not pca_success: return False

            # --- STEP 2b: GEOMETRY (Génère l'Atlas JSON) ---
            geometry_wrapper = RegionalGeometryWrapper(self.universe_id)
            geo_success = geometry_wrapper.run_regional_audit()
            if not geo_success: return False

            # --- STEP 2c: PROFILE GENERATION (Après l'Atlas !) ---
            # On charge l'Atlas qui vient d'être créé pour avoir les bons secteurs
            atlas_path = list(self.processed_dir.glob("geometry_atlas_*.json"))[-1]
            with open(atlas_path, 'r') as f:
                atlas_data = json.load(f)

            loadings_path = self.processed_dir / "pca_loadings.csv"
            df_loadings = pd.read_csv(loadings_path, index_col=0)

            profile_path = self.base_processed_dir / "pc_business_profile.csv"

            # Appel de la fonction de mapping (celle qui utilise l'Atlas)
            self._generate_pc_profile_mapped(df_loadings, atlas_data, profile_path)

            logger.info(f"🏆 [PHASE 2] SUCCESSFUL")
            return True

        except Exception as e:
            logger.error(f"💥 Critical Error: {str(e)}")
            return False

    def _generate_pc_profile_mapped(self, df_loadings, atlas_data, output_path):
        """
        Génère le profil en mappant Tickers -> Secteurs de l'Atlas.
        """
        logger.info(f"📊 Syncing PC Profile with Atlas Sectors...")

        # 1. Création du dictionnaire inverse Ticker -> Secteur
        ticker_to_group = {}
        for sector, content in atlas_data.items():
            if isinstance(content, dict) and "topology" in content:
                for t in content["topology"].get("tickers", []):
                    ticker_to_group[t] = sector

        profile_data = []
        for pc_col in df_loadings.columns:
            dominant_ticker = df_loadings[pc_col].abs().idxmax()
            # On récupère le nom du secteur (ex: REAL_ESTATE_PORTUGAL)
            group_name = ticker_to_group.get(dominant_ticker, "Unknown")

            profile_data.append({
                "PC": pc_col,
                "Business_Group": group_name,
                "Top_Asset": dominant_ticker
            })

        # 2. Sauvegarde avec Force Refresh (Timestamp)
        df_profile = pd.DataFrame(profile_data)
        if output_path.exists():
            output_path.unlink() # Tue l'ancien fichier

        df_profile.to_csv(output_path, index=False)
        logger.info(f"✅ Profile saved and synced: {output_path}")


if __name__ == "__main__":
    orchestrator = Phase2Orchestrator()
    orchestrator.execute_full_pipeline()