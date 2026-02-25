import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path

logger = logging.getLogger("SectorHeatmap")

def plot_sector_heatmaps(metrics_df, labels, save_path):
    """
    Step 8: Sectorial Stress Distribution.
    Visualizes the Dp (Torsion) and Outflow (Contagion) density by Business Group.
    """
    try:
        # 1. Data Prep: Grouping by Business Group
        groups = metrics_df['Business_Group'].unique()
        n_groups = len(groups)

        # Grid calculation (Standardized 4-column layout)
        ncols = 4
        nrows = int(np.ceil(n_groups / ncols))

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, 5 * nrows), facecolor='white')
        axes = axes.flatten()

        # 2. Iterative Rendering
        for i, group in enumerate(groups):
            ax = axes[i]
            sector_data = metrics_df[metrics_df['Business_Group'] == group]

            if sector_data.empty: continue

            # Create a localized Stress Matrix
            # Mapping Dp (Relief) vs Outflow (Power)
            pivot = sector_data.pivot_table(index='PC', values=['Dp', 'Outflow'])

            sns.heatmap(pivot.T, annot=True, cmap="YlOrRd", cbar=False, ax=ax,
                        linewidths=.5, fmt=".2f")

            ax.set_title(f"STRESS: {group}", fontsize=12, fontweight='bold')
            ax.tick_params(axis='both', which='major', labelsize=8)

        # 3. Cleanup of unused axes
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        # 4. Institutional Branding (Top Padding)
        plt.suptitle(f"Sectorial Stress Heatmaps - Risk Topology Phase 3\nInstitutional Exposure Concentration Analysis",
                     fontsize=22, fontweight='bold', y=0.98)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✅ FIG8: Sector Heatmaps generated at {save_path}")
        return True

    except Exception as e:
        logger.error(f"💥 Error in Sector Heatmaps: {e}", exc_info=True)
        return False