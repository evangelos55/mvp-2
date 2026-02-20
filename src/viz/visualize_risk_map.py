import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import logging
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

def plot_risk_geometry_map(ricci_matrix=None, pc_profile=None, labels=None, save_path=None, **kwargs):
    """
    Figure 2: Risk Geometry Map.
    Optimized for Alpha Generation: Scans PC1-PC60 and uses Ricci for topology.
    """
    try:
        # 1. PARAMETERS & INPUTS (Flexible extraction)
        # Allows both positional and keyword arguments from the orchestrator
        ricci_matrix = ricci_matrix if ricci_matrix is not None else kwargs.get('ricci_matrix')
        pc_profile = pc_profile if pc_profile is not None else kwargs.get('pc_profile')
        labels = labels if labels is not None else kwargs.get('labels')
        save_path = save_path if save_path is not None else kwargs.get('save_path')
        
        contagion_matrix = kwargs.get('contagion_matrix')
        outflow_values = kwargs.get('outflow_values')
        top_n = kwargs.get('top_n', 15)
        
        # Ensure institutional date formatting
        snapshot_date = kwargs.get('snapshot_date')
        if not snapshot_date:
            snapshot_date = datetime.now().strftime("%Y-%m-%d")
        analysis_date = snapshot_date

        # 2. DYNAMIC RICCI INJECTION & ALPHA SCAN (PC1-PC60)
        df = pc_profile.copy()
        
        # Identify the stress column (Stability or Ricci)
        stability_col = next((c for c in df.columns if 'Stability' in c or 'Ricci' in c), None)
        
        # Injection: If the column is missing in CSVs, inject directly from Ricci Matrix diagonal
        if stability_col is None and ricci_matrix is not None:
            # Ricci diagonal represents the self-stability of each dimension
            df['Stability'] = ricci_matrix.diagonal()[:len(df)]
            stability_col = 'Stability'
            logger.info("Ricci Matrix diagonal injected into PC profile for alpha selection.")

        # Robust PC index extraction for the PC1-PC60 range filter
        df['pc_idx'] = df['PC'].apply(
            lambda x: int(''.join(filter(str.isdigit, str(x)))) if any(c.isdigit() for c in str(x)) else 999
        )
        
        # Filter range: focusing on deep stress components
        target_range = df[df['pc_idx'] <= 60].copy()
        
        # Selection: Pick the top N components with the most negative Ricci (Maximum Stress)
        if stability_col:
            target_range[stability_col] = pd.to_numeric(target_range[stability_col], errors='coerce')
            plot_df = target_range.sort_values(stability_col, ascending=True).head(top_n).copy()
            logger.info(f"Alpha Selection: {top_n} stressed PCs identified.")
        else:
            plot_df = target_range.head(top_n).copy()

        # 3. GEOMETRIC POSITIONING (RICCI TOPOLOGY)
        # Stressed components (negative Ricci) are projected to the outer boundary (r=0.9)
        s_vals = plot_df[stability_col].values
        s_min, s_max = s_vals.min(), s_vals.max()
        denom = (s_max - s_min) if s_max != s_min else 1.0
        radii = 0.2 + 0.7 * (1.0 - (s_vals - s_min) / denom)
        
        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)
        plot_df['x'], plot_df['y'] = radii * np.cos(theta), radii * np.sin(theta)

        # 4. GRAPHICAL RENDERING
        fig, ax = plt.subplots(figsize=(14, 16), facecolor='white')
        ax.set_aspect('equal')
        
        # Radial Stability Zones (Background)
        for r_zone in [0.3, 0.6, 0.9]:
            ax.add_artist(plt.Circle((0, 0), r_zone, color='gray', fill=False, ls='--', alpha=0.2))

        # 5. CONTAGION FLOWS (HEDGE RELATIONSHIPS)
        coords = {row['PC']: (row['x'], row['y']) for _, row in plot_df.iterrows()}
        if contagion_matrix is not None:
            all_pcs = pc_profile['PC'].tolist()
            abs_mat = np.abs(contagion_matrix)
            # Filter for the most significant systemic forces (90th percentile)
            threshold = np.percentile(abs_mat, 90) 
            
            for i_id in plot_df['PC']:
                for j_id in plot_df['PC']:
                    if i_id == j_id: continue
                    try:
                        idx_i, idx_j = all_pcs.index(i_id), all_pcs.index(j_id)
                        if abs_mat[idx_i, idx_j] > threshold:
                            # Directional logic: flow moves from higher outflow to lower
                            if outflow_values is not None and outflow_values[idx_i] > outflow_values[idx_j]:
                                src, dst = coords[i_id], coords[j_id]
                            else:
                                src, dst = coords[j_id], coords[i_id]
                            
                            ax.annotate("", xy=dst, xytext=src, 
                                        arrowprops=dict(arrowstyle="->", color="gray", alpha=0.3, lw=1.5))
                    except ValueError: continue

        # 6. NODES & INSTITUTIONAL LABELS
        for _, row in plot_df.iterrows():
            # Colors and markers mapped from labels and metadata
            sec_color = labels['sectors'].get(row['Sector'], 'gray')
            # Fallback hierarchy for markers: Country -> Continent -> Default
            geo_marker = labels['continents'].get(row.get('Country'), 
                         labels['continents'].get(row.get('Continent'), 'o'))
            
            ax.scatter(row['x'], row['y'], c=sec_color, marker=geo_marker, 
                       s=1100, edgecolors='black', linewidths=1.2, zorder=5)
            
            ax.text(row['x'], row['y'], str(row['PC']), color='white', 
                    ha='center', va='center', weight='bold', fontsize=9, zorder=6)

        # Add Legend Blocks (Sectors & Geography)
        _add_institutional_legends(ax, labels)

        # Final Formatting
        plt.title(f"{labels['titles']['fig2']}\nRisk Snapshot: {analysis_date}", 
                  fontsize=22, weight='bold', pad=40)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.3, 1.1)
        ax.axis('off')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"FIG 2 generated successfully: {save_path}")
        return True

    except Exception as e:
        logger.error(f"Error in Risk Map generation: {e}", exc_info=True)
        return False

def _add_institutional_legends(ax, labels):
    """Adds professional legend blocks for Sectors and Geography."""
    # Sector Legend (Bottom Left)
    s_h = [Line2D([0], [0], marker='o', color='w', label=s, mfc=c, ms=10) 
            for s, c in labels['sectors'].items() if s != "Unknown"]
    l1 = ax.legend(handles=s_h, title="Sectors", loc="lower left", 
                   bbox_to_anchor=(-0.1, -0.15), ncol=3, fontsize=8)
    ax.add_artist(l1)
    
    # Geography Legend (Bottom Right)
    g_h = [Line2D([0], [0], marker=m, color='w', label=g, mfc='gray', ms=10, mec='k') 
            for g, m in labels['continents'].items() if g not in ["Unknown", "Global"]]
    ax.legend(handles=g_h, title="Geography", loc="lower right", 
              bbox_to_anchor=(1.1, -0.15), ncol=2, fontsize=8)