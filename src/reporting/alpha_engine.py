import numpy as np
import pandas as pd
import logging
from scipy.linalg import inv
from pathlib import Path

# --- Configuration du Logger ---
logger = logging.getLogger("AlphaEngine")

class AlphaGeometricEngine:
    """
    Moteur unifié de Phase 3.
    Calcule la torsion (contagion), les flux (Inflow/Outflow)
    et génère les signaux stratégiques sans dépendances cycliques.
    """

    def __init__(self, epsilon=1e-6):
        """
        Initialisation du moteur.
        :param epsilon: Petite valeur pour la régularisation de la matrice de précision (Tikhonov).
        """
        self.epsilon = epsilon

    def compute_contagion_matrix(self, factors_df):
        """
        Génère la matrice de tension N x N basée sur l'inverse de la covariance (Précision).
        La matrice de précision représente les couplages directs 'libérés' du bruit.
        """
        try:
            logger.info("📐 Calcul de la matrice de contagion (Torsion)...")

            # Extraction des données numériques (on ignore la colonne Date si présente)
            if 'Date' in factors_df.columns:
                data = factors_df.drop(columns=['Date']).values
            else:
                data = factors_df.values

            # 1. Calcul de la Covariance
            cov = np.cov(data, rowvar=False)
            dim = cov.shape[0]

            # 2. Régularisation (Stabilité du Manifold)
            spd_matrix = cov + np.eye(dim) * self.epsilon

            # 3. Calcul de la Matrice de Précision (Fisher Information Approximation)
            precision = inv(spd_matrix)

            # 4. Extraction de la Contagion (Valeurs absolues hors diagonale)
            contagion = np.abs(precision)
            np.fill_diagonal(contagion, 0) # On se concentre sur les interactions inter-PC

            logger.info(f"✅ Matrice de contagion générée ({dim}x{dim}).")
            return contagion

        except Exception as e:
            logger.error(f"❌ Erreur lors du calcul de la contagion : {e}")
            raise

    def compute_flow_metrics(self, contagion_matrix, pc_columns):
        """
        Calcule les vecteurs Outflow (Épicentre) et Inflow (Vulnérabilité).
        """
        try:
            # Outflow : Somme des lignes (force exercée par une PC sur le système)
            outflow = np.sum(contagion_matrix, axis=1)

            # Inflow : Somme des colonnes (stress reçu par une PC)
            inflow = np.sum(contagion_matrix, axis=0)

            metrics_df = pd.DataFrame({
                'PC': pc_columns,
                'Outflow': outflow,
                'Inflow': inflow,
                'Net_Flow': outflow - inflow
            })

            return metrics_df

        except Exception as e:
            logger.error(f"❌ Erreur lors du calcul des flux : {e}")
            return pd.DataFrame()

    def map_signals_to_assets(self, metrics_df, loadings_df, top_n=5):
        """
        Lie les scores de torsion aux actifs physiques les plus contributeurs.
        Identifie l'épicentre du risque (Max Outflow).
        """
        try:
            logger.info("🎯 Mapping des signaux géométriques vers les actifs...")

            # Identification de l'épicentre (la PC qui perturbe le plus)
            if metrics_df.empty:
                return None

            epicenter_pc = metrics_df.sort_values(by="Outflow", ascending=False).iloc[0]['PC']

            # Extraction des actifs dominants pour cette PC
            if epicenter_pc in loadings_df.columns:
                top_assets = loadings_df[epicenter_pc].abs().sort_values(ascending=False).head(top_n)
                logger.info(f"🔥 Épicentre identifié : {epicenter_pc}")

                return {
                    "epicenter": epicenter_pc,
                    "critical_assets": top_assets.index.tolist(),
                    "outflow_score": metrics_df.sort_values(by="Outflow", ascending=False).iloc[0]['Outflow']
                }

            return None

        except Exception as e:
            logger.error(f"❌ Erreur lors du mapping des actifs : {e}")
            return None

    def execute_alpha_pipeline(self, factors_df, loadings_df):
        """
        Exécution simplifiée pour le Strategic Reporter.
        """
        try:
            # 1. Torsion
            contagion = self.compute_contagion_matrix(factors_df)

            # 2. Flux
            pc_cols = [c for c in factors_df.columns if c != 'Date']
            metrics = self.compute_flow_metrics(contagion, pc_cols)

            # 3. Alpha Assets
            signals = self.map_signals_to_assets(metrics, loadings_df)

            return {
                "contagion_matrix": contagion,
                "metrics": metrics,
                "signals": signals
            }
        except Exception as e:
            logger.error(f"💥 Échec du pipeline Alpha Engine : {e}")
            return None