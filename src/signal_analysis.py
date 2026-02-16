import numpy as np
import pandas as pd
from scipy.stats import entropy
from scipy.signal import welch
import logging

# --- Setup Logger ---
logger = logging.getLogger(__name__)

# =================================================================
# SECTION 1: MACRO-STRUCTURE (The Cone de Evangelos)
# =================================================================

def compute_papadopoulos_distance(matrices):
    """
    Computes the Papadopoulos Distance (Dp).
    Measures structural tension and proximity to the Singularity Wall[cite: 2, 4].
    Formula: Dp = ||ln(Eigenvalues)||.
    """
    logger.info("📐 Computing Papadopoulos Distance (Macro Tension)...")
    try:
        # Extract eigenvalues for each SPD matrix
        eigvals = np.linalg.eigvalsh(matrices)
        # Numerical safeguard: clip to avoid ln(0)
        log_eigvals = np.log(np.clip(eigvals, 1e-9, None))
        # Dp is the L2 norm of log-eigenvalues 
        dp_values = np.sqrt(np.sum(log_eigvals**2, axis=1))
        
        logger.info(f" ✅ Dp computed successfully (Max: {np.max(dp_values):.4f})")
        return dp_values
    except Exception as e:
        logger.error(f" 💥 Error computing Dp: {e}")
        return np.zeros(len(matrices))

def compute_topological_survival_score(matrices):
    """
    Computes the Topological Survival Score (TSS %).
    Measures the 'Diversification Oxygen' remaining in the N-series system.
    Ratio between Geometric Mean and Arithmetic Mean of eigenvalues[cite: 1].
    """
    logger.info("🛡️ Computing Topological Survival Score (TSS)...")
    try:
        eigvals = np.linalg.eigvalsh(matrices)
        
        # Geometric Mean (G) and Arithmetic Mean (A)
        g_mean = np.exp(np.mean(np.log(np.clip(eigvals, 1e-9, None)), axis=1))
        a_mean = np.mean(eigvals, axis=1)
        
        # TSS formula as used in the URF Radar [cite: 1]
        tss = (g_mean / a_mean) * 100
        logger.info(f" ✅ TSS computed (Current: {tss[-1]:.2f}%)")
        return tss
    except Exception as e:
        logger.error(f" 💥 Error computing TSS: {e}")
        return np.zeros(len(matrices))

# =================================================================
# SECTION 2: SECTORAL ANALYSIS (N-Series Complexity)
# =================================================================
def compute_multivariate_spectral_entropy(df_factors, window=21):
    """
    Compute time-varying spectral entropy (Shannon) from PCA factors.
    Entropy(t) is computed from the eigenvalues of the rolling covariance matrix.

    Parameters
    ----------
    df_factors : pd.DataFrame
        PCA factor time series (PC1..PCn), indexed by date.
    window : int
        Rolling window size for covariance estimation.

    Returns
    -------
    entropy_series : pd.Series
        Time series of spectral entropy (0–1 normalized).
    """

    import numpy as np
    import pandas as pd

    entropy_values = []
    entropy_index = []

    for i in range(window, len(df_factors)):
        window_data = df_factors.iloc[i - window:i]

        # Covariance matrix
        cov = np.cov(window_data.values.T)

        # Eigenvalues
        eigvals = np.linalg.eigvalsh(cov)

        # Remove numerical noise
        eigvals = np.clip(eigvals, 1e-12, None)

        # Normalize eigenvalues to probabilities
        p = eigvals / eigvals.sum()

        # Shannon entropy
        H = -np.sum(p * np.log(p))

        # Normalize entropy to [0, 1]
        H_norm = H / np.log(len(eigvals))

        entropy_values.append(H_norm)
        entropy_index.append(df_factors.index[i])

    entropy_series = pd.Series(entropy_values, index=entropy_index, name="Entropy")
    return entropy_series
def compute_rolling_entropy(series, window=60):
    """
    Computes entropy on a rolling window to detect phase transitions.
    Handles both Pandas Series and NumPy arrays for high-dim compatibility.
    """
    logger.info(f"🔍 Initializing rolling entropy (Window: {window})...")
    try:
        # Convert to Series if it's a NumPy array to use the rolling method
        if isinstance(series, np.ndarray):
            # If it's 3D (matrices), we take the mean or a proxy to get a 1D signal
            if series.ndim > 1:
                series = np.mean(series, axis=(1, 2))
            series = pd.Series(series)

        def _local_entropy(x):
            if np.all(np.isnan(x)): return np.nan
            # Histogram-based entropy for regime detection
            hist, _ = np.histogram(x, bins=10, density=True)
            return entropy(hist + 1e-10)

        result = series.rolling(window=window, min_periods=1).apply(_local_entropy)
        logger.info(" ✅ Rolling entropy calculation complete.")
        return result

    except Exception as e:
        logger.error(f" ⚠️ Rolling entropy failed: {e}")
        # Ensure we return something with the same length
        return pd.Series(np.zeros(len(series)))

def detect_complexity_loss(entropy_series, threshold=2.0):
    """
    Detects sudden drops in entropy (Flash Crash precursor) based on sigma thresholds[cite: 1].
    """
    try:
        # Calculate Z-score to find statistical outliers [cite: 1]
        z_score = (entropy_series - entropy_series.mean()) / entropy_series.std()
        loss_detected = z_score < -threshold
        
        if loss_detected.any():
            logger.warning(f" 🚩 ALERT: Complexity loss detected at {loss_detected[loss_detected].index[-1]}")
            
        return loss_detected
    except Exception as e:
        logger.error(f" 💥 Complexity detection error: {e}")
        return pd.Series(False, index=entropy_series.index)
    
def detect_anomalies(series, window=21, sigma=3):
    """
    Generic anomaly detection for any time series.
    Flags points outside rolling mean ± sigma * std.
    """
    rolling_mean = series.rolling(window).mean()
    rolling_std = series.rolling(window).std()

    upper = rolling_mean + sigma * rolling_std
    lower = rolling_mean - sigma * rolling_std

    positive = series > upper
    negative = series < lower

    return positive, negative
