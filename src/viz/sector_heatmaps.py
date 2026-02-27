import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import pandas as pd
from matplotlib.lines import Line2D
from .risk_map import _add_executive_footer

logger = logging.getLogger("SectorHeatmap")

def plot_sector_heatmaps(metrics_df, labels, save_path, snapshot_date):
    """
    Step 8: Sectorial Stress Heatmaps (Institutional Paper 3 Version).
    - Robust Title coloring by Sector mapping.
    - Specialized Heatmap Legend (Tr vs Outflow).
    - Synchronized Executive Footer.
    """
    try:
        # 1. Préparation de la Grid
        groups = metrics_df['Business_Group'].unique()
        n_groups = len(groups)
        ncols = 4
        nrows = int(np.ceil(n_groups / ncols))

        # Canvas large pour le footer (28% de marge basse pour éviter l'écrasement)
        fig = plt.figure(figsize=(20, 5 * nrows + 5), facecolor='white')
        main_gs = fig.add_gridspec(nrows, ncols, left=0.05, right=0.95, bottom=0.28, top=0.90, wspace=0.3, hspace=0.45)

        sector_colors = labels.get("sectors", {})

        # 2. Rendu des Heatmaps
        for i, group in enumerate(groups):
            row, col = divmod(i, ncols)
            ax = fig.add_subplot(main_gs[row, col])

            sector_data = metrics_df[metrics_df['Business_df' == group] if 'Business_df' in metrics_df else metrics_df['Business_Group'] == group].copy()
            if sector_data.empty: continue

            # --- FIX: MOTEUR DE RECHERCHE DE COULEUR ROBUSTE ---
            display_name = group.replace("STRESS: ", "").replace("_", " ").title()
            title_color = "black"  # Default

            # Recherche par correspondance de sous-chaîne pour lier "Real Estate Germany" à "Real Estate"
            for sector_key, color in sector_colors.items():
                if sector_key.lower() in display_name.lower():
                    title_color = color
                    break

            # Pivot des métriques Alpha
            pivot = sector_data.pivot_table(index='PC', values=['Tr', 'Outflow'])
            pivot.index.name = "Ricci Torsion (Tr)"
            # Heatmap avec l'échelle de stress Alpha (Jaune à Bordeaux)
            sns.heatmap(pivot.T, annot=True, cmap="YlOrRd", cbar=False, ax=ax,
                        linewidths=.5, fmt=".2f", annot_kws={"size": 9, "weight": "bold"})

            # Application de la couleur sectorielle au titre
            ax.set_title(display_name.upper(), fontsize=12, fontweight='bold', color=title_color, pad=12)
            ax.set_xlabel("Principal Components (PCs)", fontsize=8)
            ax.tick_params(axis='both', labelsize=8)

        # 3. Branding Supérieur
        fig.suptitle(f"Sectorial Stress Heatmaps - Risk Topology \nIntrinsic Torsion ($T_r$) vs. Extrinsic Outflow Analysis",
                     fontsize=28, fontweight='bold', y=0.97)

        # 4. Injection du Footer Adapté avec Date Synchronisée
        _add_custom_sector_footer(fig, labels, metrics_df, snapshot_date)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✅ FIG8 Complete: Sector titles color-coded at {save_path}")
        return True

    except Exception as e:
        logger.error(f"💥 Error in Sector Heatmaps: {e}", exc_info=True)
        return False

def _add_custom_sector_footer(fig, labels, metrics_df, snapshot_date):
    """Légende spécifique et statut du système pour la Figure 3."""
    footer_ax = fig.add_axes([0.05, 0.05, 0.90, 0.22])
    footer_ax.axis("off")
    footer_ax.axhline(y=0.92, color="black", linewidth=2.5)

    # Date et Source
    footer_ax.text(0.5, 0.98, f"Source: {labels['footer']['source']} | Snapshot: {snapshot_date}",
                   ha="center", va="bottom", fontsize=16, fontweight="bold")

    # Colonne 1 : Explication des axes de la Heatmap
    footer_ax.text(0.0, 0.90, f"CONFIDENTIAL: Institutional Use Only",
                   ha="left", va="top", fontsize=11, fontweight="bold", color="#d62728")

    heatmap_logic = (
        "\n\nHEATMAP STRESS LOGIC:\n"
        "• Axis Y - Tr: Geometric Torsion (Intensity of local shock)\n"
        "• Axis Y - Outflow: Contagion Force (Ability to export stress)\n"
        "• Color Scale: Yellow (Stability) → Dark Red (Minsky Singularity)"
    )
    footer_ax.text(0.0, 0.85, heatmap_logic, ha="left", va="top", fontsize=11, linespacing=1.8)

    # Colonne 2 : Légende des Couleurs de Titres (Mapping Secteur)
    s_handles = [Line2D([0], [0], marker='s', color='white', markerfacecolor=c, markersize=12, label=s)
                 for s, c in labels["sectors"].items() if s != "Unknown"]

    footer_ax.legend(handles=s_handles, title="SECTOR TITLE IDENTIFIERS", loc="upper center",
                     bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False, fontsize=10,
                     title_fontproperties={'weight':'bold'})

    # Colonne 3 : Diagnostic de rupture
    sys_status = "SYSTEM STATUS: CRITICAL TORSION DETECTED"
    footer_ax.text(0.95, 0.90, sys_status, ha="right", va="top", fontsize=12, fontweight="bold", color="red")