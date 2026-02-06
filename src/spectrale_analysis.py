import numpy as np
import pandas as pd
import logging
from scipy.signal import periodogram

logger = logging.getLogger(__name__)

def compute_spectral_slope(series):
    """
    Computes the slope of the Power Spectral Density (PSD).
    Helps identify if a sector is moving towards a 'Black Noise' regime (instability).
    """
    try:
        freqs, psd = periodogram(series)
        # Avoid log(0)
        psd = psd[freqs > 0]
        freqs = freqs[freqs > 0]
        
        # Linear regression in log-log space
        slope, _ = np.polyfit(np.log(freqs), np.log(psd), 1)
        return slope
    except Exception as e:
        logger.error(f" 💥 Spectral slope error: {e}")
        return np.nan

def generate_spectral_report(df_factors):
    """
    Generates a diagnostic report of spectral energy for all 17 components.
    """
    logger.info("🚀 Generating Spectral Energy Report for 17 components...")
    report = {}
    for col in df_factors.columns:
        report[col] = compute_spectral_slope(df_factors[col])
    
    logger.info(" ✅ Spectral report generated.")
    return pd.Series(report)