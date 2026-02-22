import logging
from pathlib import Path
from src.reporting.alpha_engine import AlphaSignalEngine

logger = logging.getLogger(__name__)

class AlphaHelper:
    @staticmethod
    def process_alpha_zones(vault, runtime_config, project_root):
        """
        Initializes AlphaSignalEngine with proper paths and processes zones.
        """
        root = Path(project_root)

        # Mapping des chemins requis par l'init de votre classe
        # On utilise les infos confirmées par votre commande 'tree'
        paths = {
            "geometry": root / "data/reference/geometry_data.csv", # ou data/processed
            "config": root / "config/reporting/labels.json",
            "loadings": root / "data/reference/pca_loadings.csv"
        }

        # 1. Initialisation avec les arguments requis
        engine = AlphaSignalEngine(
            geometry_path=str(paths["geometry"]),
            config_path=str(paths["config"]),
            loadings_path=str(paths["loadings"])
        )

        # 2. Extraction des données enrichies
        biz_df = vault["business_enriched"].to_pandas()
        contagion_matrix = vault.get("contagion_matrix")

        # 3. Calcul (on suppose que votre classe a une méthode extract_signals)
        # Sinon, on utilise l'Outflow pour l'épicentre
        top_risk_df = biz_df.sort_values(by="Outflow", ascending=False).head(15)
        epicenter_id = top_risk_df['PC'].values[0] if not top_risk_df.empty else "N/A"

        return {
            "epicenter_id": epicenter_id,
            "top_risk_df": top_risk_df,
            "engine_instance": engine
        }