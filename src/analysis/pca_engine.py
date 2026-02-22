import pandas as pd
import numpy as np
import os
import logging
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --- Logger Setup ---
logger = logging.getLogger("PCAEngine")

class PCAWorkflow:
    def __init__(self, universe_id="euro_alternative_100"):
        self.universe_id = universe_id
        # Résolution de la racine du projet (mvp-2/)
        self.project_root = Path(__file__).resolve().parents[2]

        # Définition des dossiers de Silos
        self.interim_dir = self.project_root / "data" / "interim" / universe_id
        self.processed_dir = self.project_root / "data" / "processed" / universe_id

        # Création du dossier de sortie si manquant
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def run_full_pca_analysis(self):
        """
        Production PCA Workflow: Processes interim data into factorial coordinates.
        Includes robust error handling and double-writing archiving.
        """
        input_file = self.interim_dir / "series_nettoyees.csv"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if not input_file.exists():
            logger.error(f"❌ Interim file missing for PCA: {input_file}")
            return False

        try:
            # 1. LOAD DATA
            df = pd.read_csv(input_file, index_col=0, parse_dates=True)
            logger.info(f"🚀 PCA Workflow started on {df.shape[1]} assets.")

            # 2. ROBUST RETURNS CALCULATION
            # Separation between Rates/Spreads and Prices to prevent singularities
            rate_cols = [col for col in df.columns if any(x in col for x in ["Spread", "Bill", "Yield", "Rate"])]
            price_cols = [col for col in df.columns if col not in rate_cols]

            df_returns = pd.DataFrame(index=df.index)

            if price_cols:
                # Log-Returns for prices with safety clip
                df_returns[price_cols] = np.log(df[price_cols].clip(lower=1e-6) / df[price_cols].clip(lower=1e-6).shift(1))

            if rate_cols:
                # Arithmetic Difference for rates
                df_returns[rate_cols] = df[rate_cols].diff()

            # 3. DEEP CLEANING
            df_returns.replace([np.inf, -np.inf], np.nan, inplace=True)
            df_returns.dropna(how='all', inplace=True)

            # Remove constant series to prevent division by zero in scaling
            df_returns = df_returns.loc[:, df_returns.std() > 1e-10]
            df_returns.fillna(0, inplace=True)
            active_dims = df_returns.shape[1]

            # 4. SCALING & PCA
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df_returns)

            # Dans PCAWorkflow.run_full_pca_analysis()
            # Juste après X_scaled = scaler.fit_transform(df_returns)

            df_normalized = pd.DataFrame(X_scaled, index=df_returns.index, columns=df_returns.columns)
            self._save_artifact(df_normalized, "normalized_returns", timestamp, is_csv=True)

            # Fit PCA (Keep all dimensions for Ricci Manifold needs)
            pca = PCA(n_components=None)
            pca_results = pca.fit_transform(X_scaled)

            # 5. DOUBLE-WRITING ARCHIVE PROTOCOL (Latest + Timestamp)
            # A. Factors
            df_factors = pd.DataFrame(pca_results, index=df_returns.index,
                                      columns=[f"PC{i+1}" for i in range(active_dims)])
            self._save_artifact(df_factors, "pca_factors", timestamp, is_csv=True)

            # B. Loadings
            df_loadings = pd.DataFrame(pca.components_.T, index=df_returns.columns,
                                       columns=[f"PC{i+1}" for i in range(active_dims)])
            self._save_artifact(df_loadings, "pca_loadings", timestamp, is_csv=True)

            # C. Scaler (Binary Persistence)
            scaler_path = self.processed_dir / "scaler.pkl"
            scaler_archive = self.processed_dir / f"scaler_{timestamp}.pkl"
            joblib.dump(scaler, scaler_path)
            joblib.dump(scaler, scaler_archive)

            # 6. VISUALIZATION (Audit Tools)
            self._generate_plots(pca, df_loadings, active_dims)

            logger.info(f"✨ PCA Success: {active_dims} components archived for {self.universe_id}.")
            return True

        except Exception as e:
            logger.error(f"💥 PCA Workflow failed: {str(e)}")
            return False

    def _save_artifact(self, df, name, timestamp, is_csv=True):
        """Helper for double-writing persistence."""
        latest_path = self.processed_dir / f"{name}.csv"
        archive_path = self.processed_dir / f"{name}_{timestamp}.csv"
        df.to_csv(latest_path)
        df.to_csv(archive_path)

    def _generate_plots(self, pca, df_loadings, active_dims):
        """Generates Scree Plot and Loadings Heatmap for the processed silo."""
        exp_var = pca.explained_variance_ratio_
        cum_var = np.cumsum(exp_var)
        n_comp_90 = np.argmax(cum_var >= 0.90) + 1

        plt.figure(figsize=(12, 6))
        plt.bar(range(1, active_dims + 1), exp_var, alpha=0.5)
        plt.step(range(1, active_dims + 1), cum_var, where='mid', color='darkred')
        plt.axhline(y=0.90, color='black', linestyle='--')
        plt.title(f"Scree Plot - 90% threshold at PC{n_comp_90}")
        plt.savefig(self.processed_dir / "pca_scree_plot.png")
        plt.close()

if __name__ == "__main__":
    workflow = PCAWorkflow()
    workflow.run_full_pca_analysis()