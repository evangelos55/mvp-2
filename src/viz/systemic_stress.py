import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import logging

logger = logging.getLogger("SystemicStress")

def plot_systemic_stress_evolution(factors_df, labels, save_path, snapshot_date):
    """
    Step 9: Temporal Torsion Monitoring - Dedicated Time-Series Version.
    - Implements a clean two-column footer for technical thresholds.
    - Removes radial geometry and sector legends for clarity.
    """
    try:
        # 1. Data Preparation
        df = factors_df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').set_index('Date')

        pca_cols = [c for c in df.columns if 'PC' in c]
        # Calculate aggregated L2-norm across the 93-series manifold
        stress_series = np.sqrt((df[pca_cols]**2).sum(axis=1))
        stress_smooth = stress_series.rolling(window=10, min_periods=1).mean()

        # 2. Canvas Setup (Institutional Vertical Format)
        fig = plt.figure(figsize=(16, 14), facecolor='white')

        # --- LAYOUT: Maintain 35% bottom space for the custom footer ---
        ax = fig.add_axes([0.1, 0.35, 0.8, 0.55])

        # 3. Curve Rendering
        ax.plot(stress_series.index, stress_series, color='gray', alpha=0.2, label="Raw Geometric Torsion")
        ax.plot(stress_smooth.index, stress_smooth, color='#d62728', lw=3, label="Systemic Stress (10d Rolling Avg)")

        # Singularity Threshold (2σ) calculation
        limit = stress_smooth.mean() + 2 * stress_smooth.std()
        ax.axhline(y=limit, color='black', ls='--', lw=2, label=f"Singularity Threshold (2σ: {limit:.2f})")

        # 4. Styling
        ax.grid(True, which='both', ls=':', alpha=0.5)
        ax.set_ylabel("Geometric Intensity ($T_r$ equivalent)", fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', frameon=True, fontsize=12, facecolor='white', framealpha=1)

        fig.suptitle("ECONOSYSMOGRAPHE - SYSTEMIC STRESS EVOLUTION\nGeometric Torsion Dynamics ($T_r$ Torsion Proxy)",
                     fontsize=26, fontweight='bold', y=0.96)

        # 5. Injection of the Dedicated Time-Series Footer
        _add_time_series_footer(fig, labels, snapshot_date, limit)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✅ FIG9: Systemic Stress with Clean Footer generated for {snapshot_date}")
        return True

    except Exception as e:
        logger.error(f"💥 Error in Systemic Stress Figure: {e}", exc_info=True)
        return False

def _add_time_series_footer(fig, labels, snapshot_date, limit_val):
    """
    Custom Footer Hack for Time-Series Analysis.
    Focuses on Temporal Logic and System Status only.
    """
    footer_ax = fig.add_axes([0.05, 0.05, 0.90, 0.25])
    footer_ax.axis("off")
    footer_ax.axhline(y=0.92, color="black", linewidth=2.5)

    # 1. Source & Date Info
    source_info = labels.get('footer', {}).get('source', "Alpha Geometric Engine")
    footer_ax.text(0.5, 0.98, f"Source: {source_info} | Snapshot: {snapshot_date}",
                   ha="center", va="bottom", fontsize=16, fontweight="bold")

    # 2. Confidentiality Branding
    footer_ax.text(0.0, 0.88, "CONFIDENTIAL: Institutional Use Only",
                   ha="left", va="top", fontsize=12, fontweight="bold", color="#d62728")

    # 3. TEMPORAL STRESS LOGIC (Replaces Radial Topology)
    logic_text = (
        f"TEMPORAL STRESS LOGIC:\n"
        f"• Critical Threshold (2σ): {limit_val:.2f}\n"
        f"• Red Line: Aggregated Geometric Torsion (Rolling 10d MA)\n"
        f"• Observation: Torsion levels above the 2σ line indicate structural regime shifts.\n"
        f"• Methodology: L2-Norm aggregation across the 93-series manifold."
    )
    footer_ax.text(0.0, 0.82, logic_text, ha="left", va="top", fontsize=13, linespacing=1.8)

    # 4. SYSTEM STATUS (Right-aligned impact box)
    status_text = "SYSTEM STATUS: MONITORING SINGULARITY"
    footer_ax.text(1.0, 0.88, status_text, ha="right", va="top",
                   fontsize=15, fontweight="bold", color="red",
                   bbox=dict(facecolor='white', edgecolor='red', alpha=0.1, pad=12))