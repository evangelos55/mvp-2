import numpy as np
import pandas as pd
import logging
import os

logger = logging.getLogger(__name__)

# ============================================================
# 1. Detect systemic PCs dynamically
# ============================================================

def detect_systemic_pcs(ricci_matrix, top_k=8):
    """
    Detects systemic PCs based on Ricci diagonal fragility.
    The most negative Ricci values correspond to the most fragile PCs.
    """
    try:
        ricci_diag = np.diag(ricci_matrix)
        systemic = np.argsort(ricci_diag)[:top_k]
        return systemic.tolist()

    except Exception as e:
        logger.error(f"Systemic PC detection failed: {e}", exc_info=True)
        return []


# ============================================================
# 2. Compute global geometric stress S(t)
# ============================================================

def compute_global_stress(ricci_series, systemic_pcs):
    """
    Computes global geometric stress S(t) as the mean negative Ricci
    across systemic PCs.
    """
    try:
        if len(systemic_pcs) == 0:
            raise ValueError("Empty systemic PC list")

        S = -np.mean(ricci_series[:, systemic_pcs, :], axis=(1, 2))
        return S

    except Exception as e:
        logger.error(f"Global stress computation failed: {e}", exc_info=True)
        return np.zeros(len(ricci_series))


# ============================================================
# 3. Calibrate mathematical gold price G(t)
# ============================================================

def compute_mathematical_gold_price(
    S_now,
    S_normal,
    S_jan,
    S_peak,
    G_normal=2200.0,
    G_jan=5400.0,
    G_peak=5600.0
):
    """
    Computes the URF Mathematical Gold Price G(t) as a calibrated linear
    function of global geometric stress S(t).

    G(t) = a * S(t) + b
    """
    try:
        if S_peak == S_normal:
            raise ZeroDivisionError("S_peak equals S_normal (invalid calibration).")

        a = (G_peak - G_normal) / (S_peak - S_normal)
        b = G_normal - a * S_normal

        G_now = a * S_now + b

        logger.info(
            f"Gold price calibrated: S_now={S_now:.4f}, G_now={G_now:.2f} USD"
        )

        return float(G_now)

    except Exception as e:
        logger.error(f"Gold price computation failed: {e}", exc_info=True)
        return float("nan")


# ============================================================
# 4. Full pipeline wrapper + SAVE to processed/
# ============================================================

def compute_and_save_gold_price(ricci_series, top_k=60, save_path="data/processed/gold_price.csv"):
    """
    Full gold price computation pipeline:
    - Detect systemic PCs
    - Compute global stress S(t)
    - Calibrate gold price G(t)
    - Save result to CSV for dashboard consumption
    """
    try:
        latest_ricci = ricci_series[-1]
        systemic_pcs = detect_systemic_pcs(latest_ricci, top_k=top_k)

        S_series = compute_global_stress(ricci_series, systemic_pcs)

        S_now = S_series[-1]
        S_normal = np.percentile(S_series, 20)
        S_jan = S_series[0]
        S_peak = np.max(S_series)

        G_now = compute_mathematical_gold_price(
            S_now=S_now,
            S_normal=S_normal,
            S_jan=S_jan,
            S_peak=S_peak
        )

        # Save to processed folder
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df = pd.DataFrame({"Gold_Math": [G_now]})
        df.to_csv(save_path, index=False)

        logger.info(f"Mathematical gold price saved to {save_path} (G={G_now:.2f})")

        return G_now

    except Exception as e:
        logger.error(f"Gold model pipeline failed: {e}", exc_info=True)
        return float("nan")
