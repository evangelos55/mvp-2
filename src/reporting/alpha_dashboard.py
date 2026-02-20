import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

def generate_alpha_dashboard(ricci_matrix, pc_meta, save_path, **kwargs):
    """
    Figure 6: Multi-View Alpha Dashboard.
    FINAL TQM INTEGRATION: Uses enriched metadata and Ricci-driven alerts.
    """
    try:
        # 1. DATA PREPARATION (Uses enriched data from orchestrator)
        df = pc_meta.copy()
        analysis_date = kwargs.get('snapshot_date') or datetime.now().strftime("%Y-%m-%d")
        
        # Ensure Stability column exists (from Ricci diagonal) 
        stability_col = next((c for c in df.columns if 'Stability' in c or 'Ricci' in c), None)
        
        # 2. ALPHA SCAN (PC1-PC60) - Select Top 10 most critical components
        df['pc_idx'] = df['PC'].apply(lambda x: int(''.join(filter(str.isdigit, str(x)))) if any(c.isdigit() for c in str(x)) else 999)
        alpha_pool = df[df['pc_idx'] <= 60].copy()
        
        # Sort by maximum stress (most negative Ricci) 
        critical_pcs = alpha_pool.sort_values(stability_col, ascending=True).head(10)

        # 3. FIGURE LAYOUT (3-Pane Strategy)
        fig = plt.figure(figsize=(20, 14), facecolor='white')
        gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.3)

        # --- PANE A: GEOMETRIC RESILIENCE (Ricci Spectrum) ---
        ax1 = fig.add_subplot(gs[0, 0])
        resilience = alpha_pool.sort_values('pc_idx')
        ax1.fill_between(resilience['pc_idx'], resilience[stability_col], color='#4A90E2', alpha=0.3)
        ax1.plot(resilience['pc_idx'], resilience[stability_col], color='#1B1464', lw=2, marker='o', ms=4)
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax1.set_title("Systemic Geometric Resilience (PC1-PC60)", fontsize=14, weight='bold')
        ax1.set_ylabel("Ricci Curvature (Stability)")

        # --- PANE B: CRITICAL ALPHA SIGNALS (Top Stressed) ---
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.axis('off')
        ax2.set_title("Strategic Allocation Signals (Top Stress)", fontsize=14, weight='bold')
        
        # Table data: PC, Sector, Stability Score
        table_data = critical_pcs[['PC', 'Sector', stability_col]].values.tolist()
        table = ax2.table(cellText=table_data, colLabels=['Component', 'Sector', 'Stress Score'], 
                          loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)

        # --- PANE C: CONTAGION SUMMARY (Placeholder for Outflow) ---
        ax3 = fig.add_subplot(gs[1, :])
        # Simple bar chart showing the stress impact per sector
        sector_stress = alpha_pool.groupby('Sector')[stability_col].mean().sort_values()
        sector_stress.plot(kind='barh', color='#A3CB38', ax=ax3)
        ax3.set_title("Average Geometric Stress by Sector", fontsize=14, weight='bold')
        ax3.set_xlabel("Mean Ricci Curvature")

        # 4. FOOTER & BRANDING
        plt.suptitle(f"ALPHA STRATEGIC DASHBOARD | {analysis_date}", fontsize=22, weight='bold', y=0.96)
        plt.figtext(0.5, 0.02, "Alpha Geometric Engine | Risk Analytics Division | Confidential", 
                    ha='center', fontsize=12, weight='bold', color='gray')

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"FIG 6 Dashboard generated successfully: {save_path}")
        return True

    except Exception as e:
        logger.error(f"Error generating Alpha Dashboard: {e}", exc_info=True)
        return False