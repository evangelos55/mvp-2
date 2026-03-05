import pandas as pd
import numpy as np
import os
import logging
from sklearn.decomposition import PCA
from pathlib import Path

# --- Configuration du Logger ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("PCA_Universal_World")

class PCAEngineUniversal:
    def __init__(self, input_path="data/raw/paper3_82_normalized.csv"):
        self.input_path = Path(input_path)
        self.ref_dir = Path("data/reference")
        self.ref_dir.mkdir(parents=True, exist_ok=True)
        
        # On ajoute '_world' pour ne pas écraser l'ancien pipeline
        self.output_loadings = self.ref_dir / "pca_loadings_world.csv"
        self.output_factors = self.ref_dir / "pca_factors_data_world.csv"

    def run(self, n_components=0.95):
        if not self.input_path.exists():
            logger.error(f"❌ Fichier normalisé introuvable : {self.input_path}")
            return

        # 1. Chargement des Z-scores (déjà normalisés par data_normalizer)
        df = pd.read_csv(self.input_path, index_col=0, parse_dates=True)
        logger.info(f"🚀 Calcul PCA sur {df.shape[1]} séries (Version World)")

        # 2. Fit PCA
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(df)
        
        # 3. Export des Loadings (Poids des actifs dans les PC)
        # C'est ici que main.py verra les noms 'MSCI_Energy', etc.
        loadings = pd.DataFrame(
            pca.components_.T,
            index=df.columns,
            columns=[f"PC{i+1}" for i in range(pca.n_components_)]
        )
        loadings.to_csv(self.output_loadings)
        
        # 4. Export des Factors (Coordonnées temporelles)
        factors = pd.DataFrame(
            pca_result,
            index=df.index,
            columns=[f"PC{i+1}" for i in range(pca.n_components_)]
        )
        factors.to_csv(self.output_factors)

        logger.info(f"✅ PCA terminée. Fichiers '_world' générés dans {self.ref_dir}")
        logger.info(f"📊 Variance expliquée : {sum(pca.explained_variance_ratio_)*100:.2f}%")

if __name__ == "__main__":
    engine = PCAEngineUniversal()
    engine.run()