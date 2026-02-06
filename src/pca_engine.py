import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler("analysis_pca.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

def run_full_pca_analysis(input_file):
    """
    Complete PCA Pipeline: Stationarization -> Scaling -> 17-component PCA -> Plotting
    """
    # 1. Setup paths
    processed_dir = "data/processed"
    if not os.path.exists(processed_dir): os.makedirs(processed_dir)
    
    # 2. Load Data
    if not os.path.exists(input_file):
        logger.error(f"❌ Input file not found: {input_file}")
        return
    
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    logger.info(f"🚀 Loaded data: {df.shape[0]} rows x {df.shape[1]} series")

    # 3. Pre-processing
    # Stationarity via Log-Returns (Critical for time series PCA)
    df_returns = np.log(df / df.shift(1)).dropna()
    
    # Normalization (StandardScaler)
    scaler = StandardScaler()
    scaled_returns = scaler.fit_transform(df_returns)
    
    # 4. Full PCA (17 Components)
    n_cols = df_returns.shape[1]
    pca = PCA(n_components=n_cols)
    pca_features = pca.fit_transform(scaled_returns)
    
    # 5. Extract Results
    # Factors (The time series of the components)
    df_factors = pd.DataFrame(
        pca_features, 
        columns=[f'PC{i+1}' for i in range(n_cols)], 
        index=df_returns.index
    )
    
    # Loadings (The weight of each sector in each component)
    df_loadings = pd.DataFrame(
        pca.components_.T, 
        columns=[f'PC{i+1}' for i in range(n_cols)], 
        index=df_returns.columns
    )

    # 6. Visualization - Scree Plot
    plt.style.use('ggplot')
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    var_ratio = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)
    
    ax1.bar(range(1, n_cols + 1), var_ratio, alpha=0.6, color='tab:blue', label='Individual Variance')
    ax1.set_ylabel('Individual Variance Explained', color='tab:blue')
    ax1.set_xlabel('Principal Components')
    
    ax2 = ax1.twinx()
    ax2.plot(range(1, n_cols + 1), cum_var, marker='o', color='tab:red', label='Cumulative Variance')
    ax2.set_ylabel('Cumulative Variance', color='tab:red')
    ax2.axhline(y=0.90, color='black', linestyle='--', alpha=0.3) # 90% threshold
    
    plt.title(f'Scree Plot: Explained Variance ({n_cols} Components)')
    plt.savefig(f"{processed_dir}/scree_plot_17.png", bbox_inches='tight')
    plt.close()

    # 7. Visualization - Loadings Heatmap
    plt.figure(figsize=(16, 9))
    sns.heatmap(df_loadings, cmap='RdBu_r', center=0, annot=False)
    plt.title('PCA Loadings Heatmap: Sector Contributions to PC1-PC17')
    plt.savefig(f"{processed_dir}/loadings_heatmap_17.png", bbox_inches='tight')
    plt.close()

    # 8. Save Data
    df_factors.to_csv(f"{processed_dir}/pca_factors_17.csv")
    df_loadings.to_csv(f"{processed_dir}/pca_loadings_17.csv")
    
    logger.info(f"✅ PCA complete. Factors: {df_factors.shape}, Loadings: {df_loadings.shape}")
    logger.info(f"📊 Variance captured by first 5 PCs: {cum_var[4]:.2%}")
    logger.info(f"💾 Plots and CSVs saved in {processed_dir}")

if __name__ == "__main__":
    INPUT_PATH = "data/raw/paper3_17_series_clean.csv"
    run_full_pca_analysis(INPUT_PATH)