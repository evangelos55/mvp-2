import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

def plot_risk_geometry_map(ricci_matrix, pc_profile, labels, save_path,**kwargs):
    """
    Figure 2: Risk Geometry Map.
    FINAL RESTORATION: Semantic IDs + Contagion Flows + Top N Filtering.
    """
    try:
        # 1. Inputs
        ricci_matrix = ricci_matrix  # Global matrix (not used directly here)
        pc_profile = pc_profile            # Metadata with PC IDs
        labels = labels
        save_path = save_path
        contagion_matrix = kwargs.get('contagion_matrix')  # The Force Flow Matrix
        top_n = kwargs.get('top_n', 15)
        outflow_values = kwargs.get('outflow_values')
        # FIX DATE: On garantit une date valide pour le titre
        snapshot_date = kwargs.get('snapshot_date')
        if not snapshot_date:
            snapshot_date = datetime.now().strftime("%Y-%m-%d")
        analysis_date = snapshot_date
        
       
        analysis_date = snapshot_date  # keep naming consistent with footer/title

        # 2. Safety Check for Columns (Handling Step 4 output)
        stability_col = next(
            (c for c in pc_profile.columns if 'Stability' in c or 'Ricci' in c),
            None
        )
        # 3. Filtrage : On cherche le stress entre PC1 et PC60
        # --- BLOC DE SÉLECTION ALPHA (BULLET-PROOF) ---
        
        # A. Extraction robuste du numéro de PC pour le filtrage PC1-PC60
        full_scan_df = pc_profile.copy()
        def extract_pc_num(pc_val):
            try:
                # Gère 'PC1', 'PC 01', 1, ou 1.0
                digits = ''.join(filter(str.isdigit, str(pc_val)))
                return int(digits) if digits else 999
            except:
                return 999

        full_scan_df['pc_num_idx'] = full_scan_df['PC'].apply(extract_pc_num)
        
        # B. Filtrage du périmètre : Uniquement les 60 premières dimensions
        target_range = full_scan_df[full_scan_df['pc_num_idx'] <= 60].copy()

        # C. Identification et Nettoyage de la colonne de Stress (Ricci/Stability)
        stability_col = next((c for c in target_range.columns if 'Stability' in c or 'Ricci' in c), None)

        if stability_col:
            # Conversion forcée en numérique pour éviter les erreurs de tri
            target_range[stability_col] = pd.to_numeric(target_range[stability_col], errors='coerce')
            
            # Suppression des NaNs pour ne pas fausser le Top N
            target_range = target_range.dropna(subset=[stability_col])
            
            # Tri par Stress Maximum (Ricci le plus négatif = Instabilité maximale)
            plot_df = target_range.sort_values(stability_col, ascending=True).head(top_n).copy()
            logger.info(f"✅ Alpha Discovery: Top {top_n} stressed PCs selected from range PC1-PC60.")
        else:
            # Fallback sécurisé si aucune métrique de stress n'est trouvée
            plot_df = target_range.head(top_n).copy()
            logger.warning("⚠️ No Ricci/Stability column found. Falling back to default order.")

        # --- CALCUL DES COORDONNÉES (GÉOMÉTRIE DE RICCI) ---

        if stability_col and not plot_df[stability_col].empty:
            s_vals = plot_df[stability_col].values
            s_min, s_max = s_vals.min(), s_vals.max()
            
            # Delta de sécurité pour éviter la division par zéro
            denom = (s_max - s_min) if s_max != s_min else 1.0
            
            # LOGIQUE : Plus la valeur est négative (Stress), plus le point est proche de 0.9 (Périphérie)
            # Plus la valeur est élevée (Stabilité), plus le point est proche de 0.2 (Centre)
            radii = 0.2 + 0.7 * (1.0 - (s_vals - s_min) / denom)
        else:
            radii = np.linspace(0.8, 0.2, len(plot_df))

        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)
        plot_df['x'] = radii * np.cos(theta)
        plot_df['y'] = radii * np.sin(theta)

        # 4. Figure Setup (Matching Fig 1 standards)
        fig, ax = plt.subplots(figsize=(12, 12), facecolor='white')
        ax.set_aspect('equal')

        # Draw Background Radial Zones
        config = labels['layouts']['fig2_radial']
        for zone in config.values():
            circle = plt.Circle(
                (0, 0),
                zone['radius'],
                color=zone['color'],
                fill=False,
                ls='--',
                alpha=0.3
            )
            ax.add_artist(circle)
            # ax.text(0, zone['radius'] + 0.02, zone['label'],
            #         color=zone['color'], weight='bold',
            #         ha='center', fontsize=9)

        # 5. Position Calculation
        stability_vals = (
            plot_df[stability_col].values
            if stability_col
            else np.linspace(0, 1, len(plot_df))
        )
        radii = 0.15 + 0.75 * (
            1.0 - (stability_vals - stability_vals.min())
            / (stability_vals.max() - stability_vals.min() + 1e-9)
        )
        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)

        plot_df['x'] = radii * np.cos(theta)
        plot_df['y'] = radii * np.sin(theta)

        # Create a mapping for contagion lines [PC_ID -> Coordinates]
        coords = {(row['PC']): (row['x'], row['y']) for _, row in plot_df.iterrows()}
        pc_list = plot_df['PC'].tolist()

        # 6. Restore Contagion Flows (Aligned with Fig1 logic)
        if contagion_matrix is not None:
            all_pcs = pc_profile['PC'].tolist()

            # Dynamic normalisation
            abs_mat = np.abs(contagion_matrix)
            fmin, fmax = abs_mat.min(), abs_mat.max()
            threshold = np.percentile(abs_mat, 85)  # Top 15% of forces

            for i_id in pc_list:
                for j_id in pc_list:
                    if all_pcs.index(i_id) < all_pcs.index(j_id):

                        idx_i = all_pcs.index(i_id)
                        idx_j = all_pcs.index(j_id)

                        force = abs_mat[idx_i, idx_j]
                        if force < threshold:
                            continue

                        # Normalisation
                        force_norm = (force - fmin) / (fmax - fmin + 1e-9)

                        # Institutional style (line width and transparency)
                        lw = 1 + 4 * force_norm
                        alpha = 0.25 + 0.55 * force_norm

                        # Determine direction based on outflow (higher → lower)
                        if outflow_values is not None and outflow_values[idx_i] > outflow_values[idx_j]:
                            src, dst = coords[i_id], coords[j_id]
                        else:
                            src, dst = coords[j_id], coords[i_id]

                        # Draw directional contagion arrow
                        ax.annotate(
                            "",
                            xy=dst,
                            xytext=src,
                            arrowprops=dict(
                                arrowstyle="->",
                                color="gray",
                                lw=lw,
                                alpha=alpha
                            ),
                            zorder=1
                        )

        # 7. Render Semantic Nodes
        for _, row in plot_df.iterrows():
            sector_color = labels['sectors'].get(
                row['Sector'],
                labels['sectors']['Unknown']
            )
            marker_style = labels['continents'].get(
                row['Country'],
                labels['continents'].get(
                    row['Continent'],
                    labels['continents']['Unknown']
                )
            )

            ax.scatter(
                row['x'], row['y'],
                c=sector_color,
                marker=marker_style,
                s=800,
                edgecolors='black',
                zorder=5
            )
            ax.text(
                row['x'], row['y'],
                str((row['PC'])),
                color='white',
                ha='center', va='center',
                weight='bold', fontsize=11,
                zorder=6
            )

        # 8. Legend & Footer
        _add_legend(ax, labels)
        _add_footer(fig, labels, analysis_date)

        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.3, 1.1)
        ax.axis('off')

        plt.title(
            f"{labels['titles']['fig2']}\nRisk Snapshot: {analysis_date}",
            fontsize=18,
            weight='bold',
            pad=30
        )

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✅ FIG 2 successfully restored with Contagion Flows: {save_path}")
        return True

    except Exception as e:
        logger.error(f"💥 FIG 2 failed: {e}", exc_info=True)
        return False


def _add_legend(ax, labels):
    s_el = [
        Line2D(
            [0], [0],
            marker='o',
            color='w',
            label=s,
            mfc=c,
            ms=10
        )
        for s, c in labels['sectors'].items()
        if s != "Unknown"
    ]

    g_el = [
        Line2D(
            [0], [0],
            marker=m,
            color='w',
            label=g,
            mfc='gray',
            ms=10,
            mec='k'
        )
        for g, m in labels['continents'].items()
        if g not in ["Unknown", "Global"]
    ]

    l1 = ax.legend(
        handles=s_el,
        title="Sectors",
        loc="lower left",
        bbox_to_anchor=(-0.1, -0.18),
        ncol=2,
        fontsize=8
    )
    ax.add_artist(l1)

    ax.legend(
        handles=g_el,
        title="Geography",
        loc="lower right",
        bbox_to_anchor=(1.1, -0.18),
        ncol=2,
        fontsize=8
    )


def _add_footer(fig, labels, date):
    f_text = f"{labels['footer']['source']} | {labels['footer']['generated_prefix']}: {date}"
    fig.text(
        0.5, 0.04,
        f_text,
        ha='center',
        fontsize=10,
        color='gray',
        weight='bold'
    )
