import pandas as pd
import logging
# Note : On importe AlphaGeometricEngine car c'est le nom dans votre fichier alpha_engine.py
from src.reporting.alpha_engine import AlphaGeometricEngine

logger = logging.getLogger(__name__)

class AlphaHelper:
    """
    Bridge between Geometric Flow and Strategic Visualization.
    """

    @staticmethod
    def process_alpha_zones(vault, top_n=15):
        """
        Runs the Alpha Engine and prepares datasets for the Risk Map.
        """
        # Initialisation de votre moteur (nom exact du fichier alpha_engine.py)
        # On passe les chemins si nécessaire, ou on adapte selon votre init
        engine = AlphaGeometricEngine(
            geometry_path=None,
            config_path="config/reporting/labels.json",
            loadings_path=None
        )

        # Extraction des données enrichies par l'étape 4
        biz_df = vault["business_enriched"].to_pandas()
        contagion_matrix = vault.get("contagion_matrix")

        # On définit l'épicentre par le plus gros Outflow (Perturbation)
        epicenter_row = biz_df.sort_values(by="Outflow", ascending=False).head(1)
        epicenter_id = epicenter_row['PC'].values[0] if not epicenter_row.empty else "N/A"

        # Top 15 pour la Figure 2
        top_risk_df = biz_df.sort_values(by="Outflow", ascending=False).head(top_n)

        return {
            "epicenter_id": epicenter_id,
            "top_risk_df": top_risk_df,
            "biz_df": biz_df
        }