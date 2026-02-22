import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import logging
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

def plot_risk_geometry_map(pc_meta, labels, save_path, **kwargs):
    """
    Figure 2: Risk Geometry Map.
    Zero-Copy Architecture: Reads directly from the pc_meta pointer.
    Agnostic Dimension: Auto-detects PC range (e.g., PC1-PC93).
    """
    try:
        # 1. AGNOSTIC DIMENSION DETECTION
        # No more hardcoded PC60 limit. We scan the Vault data directly.
        available_pcs = pc_meta['PC'].tolist()
        max_pc_idx = len(available_pcs)
        logger.info(f"Agnostic Scan: {max_pc_idx} dimensions detected for Paper 3 Analysis.")

        # Data extraction (Zero-copy principle: we use the pointer pc_meta)
        df = pc_meta

        # Identify the stress column (Stability or Ricci)
        stability_col = next((c for c in df.columns if 'Stability' in c or 'Ricci' in c), 'Stability')
        top_n = kwargs.get('top_n', 15)

        # Ensure institutional date formatting
        snapshot_date = kwargs.get('snapshot_date', datetime.now().strftime("%Y-%m-%d"))

        # 2. ALPHA SELECTION & DIFFERENTIAL TOPOLOGY
        # Sorting by most negative Ricci (Maximum Stress) across ALL dimensions
        df[stability_col] = pd.to_numeric(df[stability_col], errors='coerce')
        plot_df = df.sort_values(stability_col, ascending=True).head(top_n).copy()

        # Differential Relief Logic (Handle extreme Ricci scale -5e10)
        s_vals = plot_df[stability_col].values
        s_min, s_max = s_vals.min(), s_vals.max()
        s_range = (s_max - s_min) if s_max != s_min else 1.0

        # Mapping variance to radius: Stress -> Wall (r=0.95), Stability -> Center (r=0.25)
        # We use sqrt expansion to ensure visibility in the 93 PC manifold
        r_linear = 0.25 + 0.70 * (1.0 - (s_vals - s_min) / s_range)
        radii = np.sqrt(r_linear)

        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)
        plot_df['x'], plot_df['y'] = radii * np.cos(theta), radii * np.sin(theta)

        # 3. GRAPHICAL RENDERING
        fig, ax = plt.subplots(figsize=(14, 18), facecolor='white') # Increased height for footer
        ax.set_aspect('equal')

        # Radial Stability Zones (Background)
        for r_zone in [0.3, 0.6, 0.9]:
            ax.add_artist(plt.Circle((0, 0), r_zone, color='gray', fill=False, ls='--', alpha=0.2))

        # 4. CONTAGION FLOWS (HEDGE RELATIONSHIPS)
        coords = {row['PC']: (row['x'], row['y']) for _, row in plot_df.iterrows()}
        contagion_matrix = kwargs.get('contagion_matrix')
        if contagion_matrix is not None:
            abs_mat = np.abs(contagion_matrix)
            threshold = np.percentile(abs_mat, 90)
            for i_id in plot_df['PC']:
                for j_id in plot_df['PC']:
                    if i_id == j_id: continue
                    try:
                        idx_i, idx_j = available_pcs.index(i_id), available_pcs.index(j_id)
                        if abs_mat[idx_i, idx_j] > threshold:
                            src, dst = coords[i_id], coords[j_id]
                            ax.annotate("", xy=dst, xytext=src,
                                        arrowprops=dict(arrowstyle="->", color="gray", alpha=0.3, lw=1.5))
                    except ValueError: continue

        # 5. NODES & INSTITUTIONAL LABELS
        for _, row in plot_df.iterrows():
            sec_color = labels['sectors'].get(row['Sector'], 'gray')
            geo_marker = labels['continents'].get(row.get('Country'),
                                                  labels['continents'].get(row.get('Continent'), 'o'))

            ax.scatter(row['x'], row['y'], c=sec_color, marker=geo_marker,
                       s=1100, edgecolors='black', linewidths=1.2, zorder=5)

            ax.text(row['x'], row['y'], str(row['PC']), color='white',
                    ha='center', va='center', weight='bold', fontsize=9, zorder=6)

        # 6. INSTITUTIONAL FOOTER ADJUSTMENTS
        # Lowering the legend block by 30px (y = -0.25) and shifting Geography right (x = 1.15)
        _add_institutional_legends(ax, labels)

        # Final Formatting
        plt.title(f"{labels['titles']['fig2']}\nRisk Snapshot: {snapshot_date}",
                  fontsize=22, weight='bold', pad=40)

        # Ensure circular frame is not clipped
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.40, 1.15)
        ax.axis('off')

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✅ FIG2 (Risk Map) generated for {max_pc_idx} dimensions: {save_path}")
        return True

    except Exception as e:
        logger.error(f"Error in Risk Map generation: {e}", exc_info=True)
        return False

def _add_institutional_legends(ax, labels):
    """Adds professional legend blocks with Paper 3 alignment."""
    # Sector Legend: Shifted down (y = -0.25)
    s_h = [Line2D([0], [0], marker='o', color='w', label=s, mfc=c, ms=10)
           for s, c in labels['sectors'].items() if s != "Unknown"]
    l1 = ax.legend(handles=s_h, title="SECTORIAL EXPOSURE", loc="lower left",
                   bbox_to_anchor=(-0.1, -0.25), ncol=3, fontsize=9, frameon=False)
    ax.add_artist(l1)

    # Geography Legend: Shifted right (x = 1.15) and down (y = -0.25)
    g_h = [Line2D([0], [0], marker=m, color='w', label=g, mfc='gray', ms=10, mec='k')
           for g, m in labels['continents'].items() if g not in ["Unknown", "Global"]]
    ax.legend(handles=g_h, title="GEOGRAPHIC ORIGIN", loc="lower right",
              bbox_to_anchor=(1.15, -0.25), ncol=2, fontsize=9, frameon=False)