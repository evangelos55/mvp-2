import pandas as pd
import numpy as np
import os
import logging
import joblib # Pour sauvegarder le scaler
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --- Professional Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("PCAEngine")

def run_full_pca_analysis(input_file):
    """
    Production PCA Engine: Full Dimension Adaptation.
    Projects ALL available assets into latent space without arbitrary capping.
    Essential for capturing tail-end noise (PC80-100) for FCI calculation.
    """
    try:
        # 1. DYNAMIC PATH RESOLUTION
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
        ref_dir = os.path.join(base_dir, "data", "reference")
        os.makedirs(ref_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if not os.path.exists(input_file):
            raise FileNotFoundError(f"Input data not found at: {input_file}")

        # 2. DATA LOADING & HYBRID RETURNS
        logger.info(f"🚀 Loading manifold data: {input_file}")
        df = pd.read_csv(input_file, index_col=0, parse_dates=True)
        
        rate_cols = [c for c in df.columns if any(x in c for x in ["Spread", "Bill", "Yield", "Rate"])]
        price_cols = [c for c in df.columns if c not in rate_cols]
        
        df_returns = pd.DataFrame(index=df.index)
        df_returns[price_cols] = np.log(df[price_cols].clip(lower=1e-6) / df[price_cols].clip(lower=1e-6).shift(1))
        df_returns[rate_cols] = df[rate_cols].diff()
        
        df_returns.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_returns = df_returns.loc[:, df_returns.std() > 1e-10].ffill().bfill().fillna(0)
        
        target_dim = df_returns.shape[1]
        logger.info(f"📊 Manifold Discovery: Identified {target_dim} active dimensions.")

        # 3. PCA EXECUTION (Full Spectrum)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_returns)
        
        # Sauvegarde du scaler pour la reproductibilité (Audit industriel)
        joblib.dump(scaler, os.path.join(ref_dir, f"scaler_{timestamp}.pkl"))

        pca = PCA(n_components=None) 
        pca_results = pca.fit_transform(X_scaled)

        # 4. ARCHIVING DATA
        factors_path = os.path.join(ref_dir, f"pca_factors_{timestamp}.csv")
        loadings_path = os.path.join(ref_dir, f"pca_loadings_{timestamp}.csv")
        variance_path = os.path.join(ref_dir, f"pca_variance_{timestamp}.csv")
        
        cols = [f"PC{i+1}" for i in range(target_dim)]
        df_latent = pd.DataFrame(pca_results, index=df_returns.index, columns=cols)
        df_latent.to_csv(factors_path)
        
        df_loadings = pd.DataFrame(pca.components_.T, index=df_returns.columns, columns=cols)
        df_loadings.to_csv(loadings_path)

        # Ajout : Sauvegarde de la variance expliquée (Crucial pour FCI & Gold Model)
        exp_var = pca.explained_variance_ratio_
        pd.DataFrame({"PC": cols, "Explained_Variance": exp_var}).to_csv(variance_path, index=False)

        # 5. GENERATING VISUAL REPORTS
        plt.style.use('ggplot')
        
        # A. Scree Plot
        
        fig, ax = plt.subplots(figsize=(10, 6))
        cum_var = np.cumsum(exp_var)
        ax.bar(range(1, target_dim + 1), exp_var, alpha=0.6, label='Individual Variance')
        ax.step(range(1, target_dim + 1), cum_var, where='mid', label='Cumulative Variance', color='tab:red')
        ax.set_title(f"Manifold Energy Spectrum (N={target_dim}) - {timestamp}")
        ax.set_xlabel("Principal Components")
        ax.set_ylabel("Explained Variance Ratio")
        ax.legend()
        plt.savefig(os.path.join(ref_dir, f"pca_scree_plot_{timestamp}.png"))
        plt.close()

        # B. Loadings Heatmap
        
        plt.figure(figsize=(16, 10))
        sns.heatmap(df_loadings.iloc[:, :min(30, target_dim)], cmap="RdBu_r", center=0)
        plt.title(f"Structural Risk Map (Top 30 PCs) - {timestamp}")
        plt.savefig(os.path.join(ref_dir, f"pca_loadings_heatmap_{timestamp}.png"))
        plt.close()

        logger.info(f"✅ PCA Step Complete. {target_dim} dimensions and scaler archived in: {ref_dir}")
        
        return df_latent, {
            "factors_path": factors_path,
            "variance_path": variance_path,
            "timestamp": timestamp,
            "dims": target_dim,
            "explained_variance": exp_var
        }

    except Exception as e:
        logger.error(f"💥 PCA Engine Failed: {str(e)}", exc_info=True)
        return None, None