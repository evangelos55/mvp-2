import logging
from pathlib import Path

# Importation des moteurs de production
try:
    from src.analysis.pca_engine import PCAWorkflow
    from src.analysis.geometry_analysis import RegionalGeometryWrapper
except ImportError:
    # Fallback pour exécution locale
    from pca_engine import PCAWorkflow
    from geometry_analysis import RegionalGeometryWrapper

logger = logging.getLogger("Phase2Orchestrator")

class Phase2Orchestrator:
    def __init__(self, universe_id="euro_alternative_100"):
        self.universe_id = universe_id
        self.project_root = Path(__file__).resolve().parents[2]

        # Vérification du fichier source
        self.interim_path = self.project_root / "data" / "interim" / universe_id / "series_nettoyees.csv"

    def execute_full_pipeline(self):
        """
        Orchestrates Step 2a (PCA) and Step 2b (Geometry).
        Ensures a 'Bulletproof' flow between mathematical engines.
        """
        logger.info(f"开启 [PHASE 2] Pipeline for {self.universe_id}...")

        # 1. Validation de l'existence des données intérimaires
        if not self.interim_path.exists():
            logger.error(f"❌ Données interim manquantes : {self.interim_path}")
            logger.error("Veuillez lancer la Phase 1 (Data Harvesting) en premier.")
            return False

        try:
            # --- STEP 2a: PCA & Factorial Coordinates ---
            logger.info("--- Step 2a: Principal Component Analysis ---")
            pca_engine = PCAWorkflow(self.universe_id)
            pca_success = pca_engine.run_full_pca_analysis()

            if not pca_success:
                logger.error("❌ Échec de la Step 2a (PCA). Arrêt du pipeline.")
                return False

            logger.info("✅ Step 2a completed: Factors, Loadings and Scalers saved.")

            # --- STEP 2b: Riemannian Geometry & Slicing ---
            logger.info("--- Step 2b: Riemannian Manifold Slicing ---")
            geometry_wrapper = RegionalGeometryWrapper(self.universe_id)
            geo_success = geometry_wrapper.run_regional_audit()

            if not geo_success:
                logger.error("❌ Échec de la Step 2b (Geometry).")
                return False

            logger.info("✅ Step 2b completed: Geometry Atlas generated.")

            # --- BILAN FINAL ---
            logger.info(f"🏆 [PHASE 2] SUCCESSFUL for {self.universe_id}")
            return True

        except Exception as e:
            logger.error(f"💥 Critical Error during Phase 2 Orchestration: {str(e)}")
            return False

if __name__ == "__main__":
    # Test autonome de la Phase 2
    orchestrator = Phase2Orchestrator()
    orchestrator.execute_full_pipeline()