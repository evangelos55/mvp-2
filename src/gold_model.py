import numpy as np
import pandas as pd
import logging
import os

logger = logging.getLogger(__name__)

def compute_targeted_gold_stress(ricci_series, dp_series):
    """
    Unified Stress: Combined Local Ricci Torsion and Macro Papadopoulos Tension.
    """
    try:
        # 1. Base Stress from Ricci (Local)
        # We use a proxy here or the direct calculation
        stress_local = []
        for t in range(len(ricci_series)):
            ricci_diag = np.abs(np.diag(ricci_series[t]))
            # On prend la moyenne du top 5% des courbures pour éviter la dilution
            stress_local.append(np.percentile(ricci_diag, 95))
        
        stress_local = np.array(stress_local)
        
        # 2. Macro Tension Scaling (Global)
        # We multiply local stress by the Papadopoulos Tension
        # If Dp is high (104), it amplifies the stress even if Ricci is low.
        unified_stress = stress_local * (1 + dp_series / dp_series.mean())
        
        return unified_stress

    except Exception as e:
        logger.error(f"Unified stress failed: {e}")
        return np.zeros(len(ricci_series))

def compute_and_save_gold_price(ricci_series, dp_series, save_path="data/processed/gold_price.csv"):
    try:
        S_series = compute_targeted_gold_stress(ricci_series, dp_series)
        
        S_now = S_series[-1]
        S_normal = np.percentile(S_series, 15)
        S_peak = np.max(S_series)

        # Calibration targets based on your 2026 Paper 3 Reality
        G_normal = 3300.0   # Fair Value
        G_peak = 5600.0     # Singularity Target
        
        # Linear Mapping
        slope = (G_peak - G_normal) / (S_peak - S_normal)
        intercept = G_normal - slope * S_normal
        G_now = slope * S_now + intercept

        # Persistence Logic: In a Singularity (TSS ~ 0), price doesn't drop easily
        # We ensure G_now doesn't drop below a safety floor if Dp is extreme
        if S_now < S_normal and np.max(dp_series) > 80:
             G_now = max(G_now, G_normal * 1.2) # Safety floor at 3960 USD

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        pd.DataFrame({"Gold_Math": [G_now], "S_now": [S_now]}).to_csv(save_path, index=False)
        
        logger.info(f"🎯 COHERENT CALIBRATION: S_now={S_now:.4f} -> G_now={G_now:.2f} USD")
        return float(G_now)

    except Exception as e:
        logger.error(f"Gold model failed: {e}")
        return 3300.0