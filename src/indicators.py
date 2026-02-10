import numpy as np
import pandas as pd
import logging

# --- Setup Logger ---
logger = logging.getLogger(__name__)

def compute_flash_condition_index(df_factors, window=21):
    """
    Computes the Flash Condition Index (FCI) for the 17-series system.
    Monitors the energy concentration in high-order components (PC10-PC17)
    relative to the primary market drivers (PC1-PC3).
    """
    logger.info("🚀 Computing Flash Condition Index (FCI)...")
    try:
        if df_factors.empty:
            raise ValueError("Input factors DataFrame is empty")

        # 1. Calculate rolling variance for all 17 components
        rolling_var = df_factors.rolling(window=window).var()
        
        # 2. Define component groups for fine-grained analysis
        # Perturbation/Noise group (High-order PCs)
        noise_cols = [f'PC{i}' for i in range(10, 18)] 
        # Market/Systemic group (Leading PCs)
        market_cols = [f'PC{i}' for i in range(1, 4)]
        
        # 3. Calculate the Condition Ratio
        # A rising ratio indicates that idiosyncratic perturbations (sectors) 
        # are beginning to dominate the systemic signal.
        noise_energy = rolling_var[noise_cols].sum(axis=1)
        market_energy = rolling_var[market_cols].sum(axis=1)
        
        fci = noise_energy / (market_energy + 1e-10) # Prevent division by zero
        
        logger.info(" ✅ Flash Condition Index computed successfully.")
        return fci.dropna()

    except Exception as e:
        logger.error(f" 💥 Failed to compute FCI: {e}")
        return pd.Series()

def identify_perturbation_source(df_loadings, target_pc):
    """
    Identifies which sector is the primary driver of a specific component.
    Essential for 'Paper 3' to pinpoint the origin of the stress.
    """
    logger.info(f"🔍 Identifying perturbation source for {target_pc}...")
    try:
        # Get the absolute weights for the target component (e.g., PC15)
        weights = df_loadings[target_pc].abs()
        
        # The sector with the highest loading is the 'source'
        source = weights.idxmax()
        impact = weights.max()
        
        logger.info(f" 🎯 Primary source for {target_pc}: {source} (Loading: {impact:.4f})")
        return source, impact
    except Exception as e:
        logger.error(f" 💥 Source identification error: {e}")
        return None, 0

def detect_regime_shift(velocity_series, threshold=2.5):
    """
    Uses Riemannian velocity to flag potential market regime shifts.
    🚩 Signals when the correlation structure of 17 assets is changing too fast.
    """
    try:
        # Calculate rolling Z-score of manifold velocity to normalize for volatility
        rolling_mean = velocity_series.rolling(60).mean()
        rolling_std = velocity_series.rolling(60).std()
        
        z_score = (velocity_series - rolling_mean) / (rolling_std + 1e-10)
        shifts = z_score > threshold
        
        if shifts.any():
            logger.warning(f" 🚩 REGIME SHIFT DETECTED: Velocity spike at {shifts[shifts].index[-1]}")
            
        return shifts
    except Exception as e:
        logger.error(f" 💥 Regime shift detection failure: {e}")
        return pd.Series(False, index=velocity_series.index)
    
