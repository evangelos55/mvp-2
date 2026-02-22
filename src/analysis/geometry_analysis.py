import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime
from pathlib import Path

# Import du moteur certifié
try:
    from src.analysis.riemann_engine import RiemannManifoldAnalyzer
except ImportError:
    # Fallback pour exécution directe
    from riemann_engine import RiemannManifoldAnalyzer

logger = logging.getLogger("GeometryAnalysis")

class RegionalGeometryWrapper:
    def __init__(self, universe_id="euro_alternative_100"):
        self.universe_id = universe_id
        self.project_root = Path(__file__).resolve().parents[2]

        # Chemins des Silos
        self.interim_dir = self.project_root / "data" / "interim" / universe_id
        self.processed_dir = self.project_root / "data" / "processed" / universe_id
        self.config_path = self.project_root / "config" / "universes" / f"{universe_id}.json"

        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def run_regional_audit(self):
        """
        Slices the manifold into sectors and runs the certified Riemann Engine.
        Produces the final Geometry Atlas.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        input_file = self.processed_dir / "normalized_returns.csv"
        loadings_file = self.processed_dir / "pca_loadings.csv"

        if not input_file.exists():
            logger.error(f"❌ Input missing: {input_file}")
            return False

        try:
            # 1. Chargement des données et de la config
            df_returns = pd.read_csv(input_file, index_col=0, parse_dates=True)
            with open(self.config_path, 'r') as f:
                config = json.load(f)

            # Optionnel: Chargement des loadings pour enrichir l'Atlas
            loadings = None
            if loadings_file.exists():
                loadings = pd.read_csv(loadings_file, index_col=0)

            geometry_atlas = {}
            logger.info(f"🛡️ Slicing Manifold for {self.universe_id}...")

            # 2. Boucle sur les secteurs définis dans le JSON
            for sector_name, tickers in config.get('tickers', {}).items():
                try:
                    active_tickers = [t for t in tickers if t in df_returns.columns]
                    if len(active_tickers) < 3:
                        logger.warning(f"⚠️ Sector {sector_name} skipped: Insufficient dimensions.")
                        continue

                    # Slicing des données
                    sector_data = df_returns[active_tickers]

                    # 3. Appel au moteur certifié Riemann
                    # On initialise le moteur avec les données du secteur
                    # Note: On adapte ici l'appel pour utiliser la logique interne de Ricci/TSS
                    analyzer = RiemannManifoldAnalyzer()

                    # Calcul de la matrice SPD et du TSS (Topological Survival Score)
                    # Basé sur le ratio min/max des valeurs propres du moteur original
                    spd = analyzer.compute_spd_matrix(sector_data)
                    eigvals = np.linalg.eigvalsh(spd)
                    tss = float(eigvals.min() / eigvals.max()) if eigvals.max() > 0 else 0.0

                    # 4. Construction du profil sectoriel
                    geometry_atlas[sector_name] = {
                        "metrics": {
                            "tss_score": tss,
                            "assets_count": len(active_tickers),
                            "status": "CRITICAL" if tss < 0.15 else "STRESS" if tss < 0.30 else "STABLE"
                        },
                        "topology": {
                            "tickers": active_tickers,
                            "eigenvalues": eigvals.tolist()
                        }
                    }

                    icon = "🔴" if tss < 0.15 else "🟡" if tss < 0.30 else "🟢"
                    logger.info(f"{icon} {sector_name:25} | TSS: {tss:7.2%}")

                except Exception as e:
                    logger.error(f"❌ Error in sector {sector_name}: {e}")
                    continue

            # 5. Sauvegarde de l'Atlas (Double Écriture)
            self._save_atlas(geometry_atlas, timestamp)

            return True

        except Exception as e:
            logger.error(f"💥 Geometry Wrapping failed: {str(e)}")
            return False

    def _save_atlas(self, data, timestamp):
        """Persistance de l'Atlas Géométrique dans le silo Processed."""
        latest_path = self.processed_dir / "geometry_atlas.json"
        archive_path = self.processed_dir / f"geometry_atlas_{timestamp}.json"

        for path in [latest_path, archive_path]:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)

        logger.info(f"✅ Geometry Atlas archived: {archive_path.name}")

if __name__ == "__main__":
    wrapper = RegionalGeometryWrapper()
    wrapper.run_regional_audit()