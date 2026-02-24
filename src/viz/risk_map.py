import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import logging
from datetime import datetime
import pandas as pd

# ---------------------------------------------------------------------
# Configuration du Logger
# ---------------------------------------------------------------------
logger = logging.getLogger("RiskMapEngine")

def plot_risk_geometry_map(pc_meta, labels, save_path, contagion_matrix=None, **kwargs):
    """
    Risk Geometry Contagion Map - FULL INSTITUTIONAL VERSION.
    - Title at the very top (fig.suptitle).
    - Stress-based Epicenter Positioning.
    - Multi-column Executive Footer with reordered confidentiality.
    - Extended padding to avoid peripheral truncation.
    """
    try:
        # --- 1. PRÉPARATION DES DONNÉES ---
        if "plot_df_override" in kwargs:
            plot_df = kwargs["plot_df_override"].copy()
            plot_df = plot_df.sort_values("SystemicScore", ascending=False)
            logger.info(f"✅ Exec: Drawing {len(plot_df)} systemic nodes.")
        else:
            plot_df = pc_meta.sort_values("Outflow", ascending=False).head(15).copy()

        epicenter_id = plot_df.iloc[0]['PC']
        snapshot_date = kwargs.get('snapshot_date', datetime.now().strftime("%Y-%m-%d"))

        # --- 2. GÉOMÉTRIE RADIALE ---
        s_vals = plot_df["Outflow"].values
        s_min, s_max = s_vals.min(), s_vals.max()
        s_range = (s_max - s_min) if s_max != s_min else 1.0

        radii = 0.25 + 0.70 * (1.0 - (s_vals - s_min) / s_range)
        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)

        plot_df["x"] = radii * np.cos(theta)
        plot_df["y"] = radii * np.sin(theta)
        plot_df.loc[plot_df['PC'] == epicenter_id, ['x', 'y']] = 0

        coords = {row['PC']: (row['x'], row['y']) for _, row in plot_df.iterrows()}
        available_pcs = pc_meta['PC'].tolist()

        # --- 3. RENDU DU CANEVAS (16:22) ---
        fig = plt.figure(figsize=(16, 22), facecolor='white')

        # Positionnement de l'axe principal remonté pour laisser place au footer
        ax = fig.add_axes([0.05, 0.25, 0.90, 0.65])
        ax.set_aspect('equal')
        ax.axis('off')

        # Zones radiales
        layout = labels["layouts"]["fig2_radial"]
        for layer in ["core", "induced", "periphery"]:
            r = layout[layer]["radius"]
            ax.add_artist(plt.Circle((0, 0), r, color=layout[layer].get("color", "gray"),
                                     fill=False, ls="--", lw=1.5, alpha=0.3))
            ax.text(0, r + 0.02, layout[layer]["label"], ha="center", va="bottom",
                    fontsize=14, fontweight='bold', color=layout[layer].get("color", "black"))

        # --- 4. MOTEUR DE CONTAGION ---
        if contagion_matrix is not None:
            abs_mat = np.abs(np.array(contagion_matrix))
            threshold = np.percentile(abs_mat, 90)

            for i_id in plot_df['PC']:
                targets = []
                for j_id in plot_df['PC']:
                    if i_id == j_id: continue
                    try:
                        idx_i = available_pcs.index(i_id)
                        idx_j = available_pcs.index(j_id)
                        targets.append((j_id, abs_mat[idx_i, idx_j]))
                    except (ValueError, IndexError): continue

                targets.sort(key=lambda x: x[1], reverse=True)
                for target_id, weight in targets[:3]:
                    if weight > threshold:
                        src, dst = coords[i_id], coords[target_id]
                        color_flow = "red" if weight > np.percentile(abs_mat, 95) else "gray"
                        ax.annotate("", xy=dst, xytext=src,
                                    arrowprops=dict(arrowstyle="->", color=color_flow,
                                                    alpha=0.45, lw=1.2 + (weight * 4),
                                                    shrinkA=28, shrinkB=28,
                                                    connectionstyle="arc3,rad=0.1"), zorder=1)

        # --- 5. NOEUDS & PRIORITÉ SECTORIELLE ---
        sector_colors = labels["sectors"]
        for _, row in plot_df.iterrows():
            raw_sector = str(row.get("Asset_Sector", "Unknown")).upper().replace("_", " ")

            if "REAL ESTATE" in raw_sector:
                node_color = sector_colors.get("Real Estate")
            elif "PRIVATE EQUITY" in raw_sector or "PE" in raw_sector:
                node_color = sector_colors.get("Private Equity")
            elif "BANKING" in raw_sector or "EU-BANKING" in raw_sector:
                node_color = sector_colors.get("EU-Banking")
            else:
                node_color = sector_colors.get(raw_sector.title(), sector_colors["Unknown"])

            country = row.get('Country', 'Unknown')
            geo_marker = labels['continents'].get(country, labels['continents']["Unknown"])

            ax.scatter(row['x'], row['y'], c=node_color, marker=geo_marker,
                       s=1600, edgecolors='black', linewidths=1.8, zorder=5)

            ax.text(row['x'], row['y'], str(row['PC']), color='white', ha='center', va='center',
                    weight='bold', fontsize=11, zorder=6,
                    path_effects=[pe.withStroke(linewidth=3, foreground="black")])

        # --- 6. PADDING & LIMITES ---
        # Padding critique pour éviter la collision avec le titre et le footer
        ax.set_xlim(-1.30, 1.30)
        ax.set_ylim(-1.55, 1.30)

        # --- 7. TITRE EN HAUT DE PAGE ---
        fig.suptitle(f"Risk Geometry Contagion Map\nInstitutional Market Concentration Analysis",
                     fontsize=32, weight='bold', y=0.96, x=0.5, ha='center')

        # --- 8. FOOTER INSTITUTIONNEL ---
        _add_executive_footer(fig, ax, labels, plot_df, snapshot_date)

        # Sauvegarde
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"🏆 FIG2 Complete: {save_path}")
        return True

    except Exception as e:
        logger.error(f"💥 Critical Error: {e}", exc_info=True)
        return False

def _add_executive_footer(fig, ax, labels, plot_df, snapshot_date):
    """Institutional 3-column footer with reordered confidentiality."""
    # Création de l'axe du footer
    footer_ax = fig.add_axes([0.05, 0.05, 0.90, 0.22])
    footer_ax.axis("off")
    footer_ax.axhline(y=0.92, color="black", linewidth=2.5)

    # Source & Timestamp
    footer_ax.text(0.5, 0.98, f"Source: {labels['footer']['source']} | Snapshot: {snapshot_date}",
                   ha="center", va="bottom", fontsize=16, fontweight="bold")

    # Colonne 1 : Confidentialité + Méthodologie
    # On place la confidentialité en haut de la colonne 1
    footer_ax.text(0.0, 0.90, f"CONFIDENTIAL: {labels['footer']['confidentiality']}",
                   ha="left", va="top", fontsize=11, fontweight="bold", color="#d62728")

    topo_text = (
        "\n\nGEOMETRIC RISK TOPOLOGY:\n"
        "• Radius (r) → 0: Systemic Epicenter\n"
        "• Radius (r) → 1: Singularity Wall\n"
        "• Flows: Top 3 contagion paths"
    )
    footer_ax.text(0.0, 0.85, topo_text, ha="left", va="top", fontsize=11, linespacing=1.8)

    # Colonne 2 : Légende Sectorielle (Centrée)
    s_handles = [Line2D([0], [0], marker='o', color='white', markerfacecolor=c, markersize=12, label=s)
                 for s, c in labels["sectors"].items() if s != "Unknown"]
    footer_ax.legend(handles=s_handles, title="SECTORIAL EXPOSURE", loc="upper center",
                     bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False, fontsize=10,
                     title_fontproperties={'weight':'bold'})

    # Colonne 3 : Légende Géographique (Droite)
    present_countries = sorted(set(plot_df["Country"].dropna().tolist()))
    g_handles = [Line2D([0], [0], marker=labels['continents'].get(c, "o"), color='white',
                        markerfacecolor='#444444', markersize=12, label=c, markeredgecolor='k')
                 for c in present_countries]
    footer_ax.legend(handles=g_handles, title="GEOGRAPHIC ORIGIN", loc="upper left",
                     bbox_to_anchor=(0.78, 0.90), ncol=1, frameon=False, fontsize=11,
                     title_fontproperties={'weight':'bold'})