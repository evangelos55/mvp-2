import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import logging
from datetime import datetime
import pandas as pd

# ---------------------------------------------------------------------
# Configuration du Logger Institutionnel
# ---------------------------------------------------------------------
logger = logging.getLogger("RiskMapEngine")

def plot_risk_geometry_map(pc_meta, labels, save_path, contagion_matrix=None, **kwargs):
    """
    Risk Geometry Contagion Map - FULL INSTITUTIONAL VERSION.
    - Zero-simplification build: restores text-shadowing and metadata typing.
    - GUI Fix: Radial expansion for satellites (PC31) to clear CORE labels.
    - Stress-based Epicenter Positioning (PC23 focal point).
    - Multi-column Executive Footer with perfect alignment.
    """
    try:
        # --- 1. PRÉPARATION DES DONNÉES (FOCUS STRESS) ---
        if "plot_df_override" in kwargs:
            plot_df = kwargs["plot_df_override"].copy()
            # On s'assure que le score systémique pilote le tri pour l'épicentre
            plot_df = plot_df.sort_values("SystemicScore", ascending=False)
            logger.info(f"✅ Exec: Drawing {len(plot_df)} systemic nodes.")
        else:
            plot_df = pc_meta.sort_values("Outflow", ascending=False).head(15).copy()

        # Identification du leader du stress
        epicenter_id = plot_df.iloc[0]['PC']
        snapshot_date = kwargs.get('snapshot_date', datetime.now().strftime("%Y-%m-%d"))

        # --- 2. GÉOMÉTRIE RADIALE & ÉCLATEMENT ---
        # Nettoyage des types pour éviter les erreurs de calcul matriciel
        s_vals = pd.to_numeric(plot_df["Outflow"].values, errors='coerce')
        s_min, s_max = np.nanmin(s_vals), np.nanmax(s_vals)
        s_range = (s_max - s_min) if s_max != s_min else 1.0

        radii = 0.25 + 0.70 * (1.0 - (s_vals - s_min) / s_range)
        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)

        plot_df["x"] = radii * np.cos(theta)
        plot_df["y"] = radii * np.sin(theta)

        # Placement forcé de l'épicentre au Barycentre (0,0)
        plot_df.loc[plot_df['PC'] == epicenter_id, ['x', 'y']] = 0

        # [PATCH GUI : ÉCLATEMENT DE L'ÉPICENTRE]
        # Pousse les satellites (PC31) hors de la zone de texte CORE
        safety_radius = 0.18
        for idx, row in plot_df.iterrows():
            if row['PC'] != epicenter_id:
                dist = np.sqrt(row['x']**2 + row['y']**2)
                if dist < safety_radius:
                    push_factor = safety_radius / dist
                    plot_df.at[idx, 'x'] *= push_factor
                    plot_df.at[idx, 'y'] *= push_factor

        coords = {row['PC']: (row['x'], row['y']) for _, row in plot_df.iterrows()}
        available_pcs = pc_meta['PC'].tolist()

        # --- 3. RENDU DU CANEVAS (FORMAT BLOOMBERG 16:22) ---
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.25, 0.90, 0.65])
        ax.set_aspect('equal')
        ax.axis('off')

        # --- 4. LABELS DES ZONES RADIALES (RESTAURATION NOIRE & DÉTOURÉE) ---
        layout = labels["layouts"]["fig2_radial"]
        for layer in ["core", "induced", "periphery"]:
            r = layout[layer]["radius"]
            ax.add_artist(plt.Circle((0, 0), r, color=layout[layer].get("color", "gray"),
                                     fill=False, ls="--", lw=1.5, alpha=0.3))

            # Restauration du label CORE en noir absolu avec effet de contour
            l_color = "black" if layer == "core" else layout[layer].get("color", "black")
            ax.text(0, r + 0.02, layout[layer]["label"].upper(), ha="center", va="bottom",
                    fontsize=14, fontweight='bold', color=l_color,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

        # --- 5. MOTEUR DE CONTAGION (EXPORT DIRECTION) ---
        if contagion_matrix is not None:
            abs_mat = np.abs(np.array(contagion_matrix))
            # Utilisation de percentiles robustes pour isoler le stress de queue
            threshold = np.percentile(abs_mat, 90)
            critical_limit = np.percentile(abs_mat, 95)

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
                        # Direction : L'épicentre exporte le choc (Minsky Flow)
                        src, dst = coords[i_id], coords[target_id]
                        color_flow = "red" if weight > critical_limit else "gray"
                        ax.annotate("", xy=src, xytext=dst,
                                    arrowprops=dict(arrowstyle="->", color=color_flow,
                                                    alpha=0.45, lw=1.2 + (weight * 4.5),
                                                    shrinkA=30, shrinkB=30,
                                                    connectionstyle="arc3,rad=0.15"), zorder=1)

        # --- 6. RENDU DES NŒUDS (RESTAURATION PATH EFFECTS) ---
        sector_colors = labels["sectors"]
        for _, row in plot_df.iterrows():
            raw_sector = str(row.get("Asset_Sector", "Unknown")).upper().replace("_", " ")

            # Priorité sectorielle pour protéger RE et PE
            if "REAL ESTATE" in raw_sector: node_color = sector_colors.get("Real Estate")
            elif "PRIVATE EQUITY" in raw_sector or "PE" in raw_sector: node_color = sector_colors.get("Private Equity")
            elif "BANKING" in raw_sector: node_color = sector_colors.get("EU-Banking")
            else: node_color = sector_colors.get(raw_sector.title(), sector_colors["Unknown"])

            marker = labels['continents'].get(row.get('Country', 'Unknown'), "o")
            ax.scatter(row['x'], row['y'], c=node_color, marker=marker, s=1600,
                       edgecolors='black', linewidths=1.8, zorder=5)

            # Restauration du texte détouré pour lisibilité institutionnelle
            ax.text(row['x'], row['y'], str(row['PC']), color='white', ha='center', va='center',
                    weight='bold', fontsize=11, zorder=6,
                    path_effects=[pe.withStroke(linewidth=3, foreground="black")])

        # --- 7. FOOTER & TITRE ---
        ax.set_xlim(-1.30, 1.30)
        ax.set_ylim(-1.55, 1.30)

        fig.suptitle(f"Risk Geometry Contagion Map\nInstitutional Market Concentration Analysis",
                     fontsize=32, weight='bold', y=0.96, x=0.5, ha='center')

        _add_executive_footer(fig, ax, labels, plot_df, snapshot_date)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return True

    except Exception as e:
        logger.error(f"💥 Error: {e}", exc_info=True); return False

def _add_executive_footer(fig, ax, labels, plot_df, snapshot_date):
    """Institutional 3-column footer with perfect alignment."""
    footer_ax = fig.add_axes([0.05, 0.05, 0.90, 0.22])
    footer_ax.axis("off")
    footer_ax.axhline(y=0.92, color="black", linewidth=2.5)

    footer_ax.text(0.5, 0.98, f"Source: {labels['footer']['source']} | Snapshot: {snapshot_date}",
                   ha="center", va="bottom", fontsize=16, fontweight="bold")

    # Colonne 1 : Confidentialité
    footer_ax.text(0.0, 0.90, f"CONFIDENTIAL: {labels['footer']['confidentiality']}",
                   ha="left", va="top", fontsize=11, fontweight="bold", color="#d62728")
    topo_text = "\n\nGEOMETRIC RISK TOPOLOGY:\n• Radius (r) → 0: Systemic Epicenter\n• Radius (r) → 1: Singularity Wall\n• Flows: Top 3 contagion paths"
    footer_ax.text(0.0, 0.85, topo_text, ha="left", va="top", fontsize=11, linespacing=1.8)

    # Colonne 2 : Secteurs
    s_handles = [Line2D([0], [0], marker='o', color='white', markerfacecolor=c, markersize=12, label=s)
                 for s, c in labels["sectors"].items() if s != "Unknown"]
    leg_sec = footer_ax.legend(handles=s_handles, title="SECTORIAL EXPOSURE", loc="upper center",
                               bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False, fontsize=10,
                               title_fontproperties={'weight':'bold'})
    footer_ax.add_artist(leg_sec)

    # Colonne 3 : Géographie
    present_countries = sorted(set(plot_df["Country"].dropna().tolist()))
    g_handles = [Line2D([0], [0], marker=labels['continents'].get(c, "o"), color='white',
                        markerfacecolor='#444444', markersize=12, label=c, markeredgecolor='k')
                 for c in present_countries]
    footer_ax.legend(handles=g_handles, title="GEOGRAPHIC ORIGIN", loc="upper left",
                     bbox_to_anchor=(0.78, 0.90), ncol=1, frameon=False, fontsize=11,
                     title_fontproperties={'weight':'bold'})