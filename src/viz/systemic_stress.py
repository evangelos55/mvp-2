import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import logging

logger = logging.getLogger("SystemicStress")

def plot_systemic_stress_evolution(factors_df, save_path, **kwargs):
    """
    Step 9: Temporal Torsion Monitoring.
    Plots the aggregate Dp (Systemic Stress) over time to detect singular peaks.
    """
    try:
        # 1. Data Processing
        df = factors_df.copy()
        if 'Date' not in df.columns:
            logger.error("❌ Step 9: Missing Date column in factors.")
            return False

        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date')

        # 2. Compute Rolling Geometric Stress (Aggregate Dp proxy)
        # We calculate the L2 norm (distance from rest state) of the top factors
        pca_cols = [c for c in df.columns if 'PC' in c]
        stress_series = np.sqrt((df[pca_cols]**2).sum(axis=1))

        # Smooth for institutional reporting
        stress_smooth = stress_series.rolling(window=10).mean()

        # 3. Figure Rendering
        fig, ax = plt.subplots(figsize=(16, 8), facecolor='white')

        ax.plot(stress_series.index, stress_series, color='gray', alpha=0.3, label="Raw Geometric Torsion")
        ax.plot(stress_smooth.index, stress_smooth, color='#d62728', lw=2.5, label="Systemic Stress (10d MA)")

        # 4. Critical Thresholds
        limit = stress_smooth.mean() + 2 * stress_smooth.std()
        ax.axhline(y=limit, color='black', ls='--', lw=1.5, label="Singularity Threshold (2σ)")

        # Styling
        ax.set_title("EconoSysmographe - Systemic Stress Evolution\nGeometric Torsion Dynamics (Rolling Dp Proxy)",
                     fontsize=20, fontweight='bold', pad=20)
        ax.set_ylabel("Geometric Intensity ($D_p$ equivalent)", fontsize=12)
        ax.legend(loc='upper left', frameon=False)
        ax.grid(True, alpha=0.2)

        # Footer branding
        plt.figtext(0.05, 0.02, "CONFIDENTIAL - Institutional Risk Geometry Analysis",
                    fontsize=10, fontweight='bold', color='#444444')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

        logger.info(f"✅ FIG9: Systemic Stress Evolution generated at {save_path}")
        return True

    except Exception as e:
        logger.error(f"💥 Error in Systemic Stress plot: {e}", exc_info=True)
        return False