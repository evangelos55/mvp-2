import pandas as pd
import numpy as np
import os
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("PCAEngine")

def run_full_pca_analysis(input_file):
    """
    Production PCA Engine: Extracts full factors and loadings for 
    high-dimensional manifold analysis (Cosmology).
    """
    # 1. Setup Reference Directory
    output_dir = "data/reference"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if not os.path.exists(input_file):
        logger.error(f"❌ Input file not found: {input_file}")
        return

    # 2. Load Master Matrix (80+ potential series)
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    logger.info(f"🚀 PCA Analysis started on {df.shape[1]} potential series.")

    # 3. Robust Returns Calculation
    # Differentiating between Rates/Spreads (Arithmetic Diff) 
    # and Prices (Log-Returns) to prevent mathematical singularities.
    rate_cols = [col for col in df.columns if any(x in col for x in ["Spread", "Bill", "Yield", "Rate"])]
    price_cols = [col for col in df.columns if col not in rate_cols]

    df_returns = pd.DataFrame(index=df.index)
    
    # Prices -> Log Returns (using 1e-6 clip to handle zeros in macro series)
    df_returns[price_cols] = np.log(df[price_cols].clip(lower=1e-6) / df[price_cols].clip(lower=1e-6).shift(1))
    
    # Rates/Spreads -> Arithmetic Difference (safely handles zero-crossing)
    df_returns[rate_cols] = df[rate_cols].diff()

    # 4. Deep Cleaning for Manifold Stability
    df_returns.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_returns.dropna(how='all', inplace=True)
    
    # Preserving Dimensions: Remove ONLY constant series (std=0) to prevent division by zero
    initial_count = df_returns.shape[1]
    df_returns = df_returns.loc[:, df_returns.std() > 1e-10]
    removed_count = initial_count - df_returns.shape[1]
    
    if removed_count > 0:
        logger.warning(f"⚠️ Removed {removed_count} constant series (no signal).")

    df_returns.fillna(0, inplace=True)
    active_dims = df_returns.shape[1]

    # 5. Scaling and PCA (Full Dimensionality)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_returns)

    # n_components=None keeps all dimensions for the Ricci Manifold
    pca = PCA(n_components=None)
    pca_results = pca.fit_transform(X_scaled)

    # 6. Save Full Results to Reference
    # These factors serve as the base coordinates for the Manifold Analysis
    df_factors = pd.DataFrame(pca_results, index=df_returns.index, 
                              columns=[f"PC{i+1}" for i in range(active_dims)])
    df_factors.to_csv(f"{output_dir}/pca_factors.csv")

    df_loadings = pd.DataFrame(
        pca.components_.T, 
        index=df_returns.columns, 
        columns=[f"PC{i+1}" for i in range(active_dims)]
    )
    df_loadings.to_csv(f"{output_dir}/pca_loadings.csv")

    # 7. Visualization: Full Scree Plot with 90% Indicator
    exp_var = pca.explained_variance_ratio_
    cum_var = np.cumsum(exp_var)
    n_comp_90 = np.argmax(cum_var >= 0.90) + 1

    plt.figure(figsize=(12, 6))
    plt.bar(range(1, active_dims + 1), exp_var, alpha=0.5, label='Individual Variance')
    plt.step(range(1, active_dims + 1), cum_var, where='mid', label='Cumulative Variance', color='darkred')
    plt.axhline(y=0.90, color='black', linestyle='--', label='90% Variance Threshold')
    plt.axvline(x=n_comp_90, color='blue', linestyle=':', label=f'90% at Component {n_comp_90}')
    
    plt.title(f"PCA Scree Plot - {active_dims} Dimensions Preserved")
    plt.xlabel("Principal Components")
    plt.ylabel("Variance Explained")
    plt.legend()
    plt.savefig(f"{output_dir}/scree_plot_full.png")
    plt.close()

    # 8. Visualization: Heatmap of first 40 PCs (capturing the core risk structure)
    plt.figure(figsize=(18, 12))
    sns.heatmap(df_loadings.iloc[:, :40], cmap="RdBu_r", center=0)
    plt.title("Cosmology Coordinates: Loadings Heatmap (Top 40 PCs)")
    plt.savefig(f"{output_dir}/loadings_heatmap_full.png")
    plt.close()

    logger.info(f"✨ PCA Complete. Preserved {active_dims} components for Manifold Analysis.")
    logger.info(f"✅ PC1 Variance: {exp_var[0]*100:.2f}% | 90% threshold at PC{n_comp_90}")
    logger.info(f"💾 Full results saved in {output_dir}")
    return df_factors, {"dims": active_dims, "explained_variance": cum_var[-1]}

if __name__ == "__main__":
    INPUT_PATH = "data/raw/euro_pilot_100.csv"
    run_full_pca_analysis(INPUT_PATH)