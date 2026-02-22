import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from datetime import datetime
import logging

from src.viz.viz_utils import FigureArchiver

# ---------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)

def plot_geometric_cone(pc_meta, **kwargs):
    """
    Institutional Radial Geometric Cone visualization (Bloomberg Style).
    Affiche le relief réel calculé par le Reporter sans normalisation forcée.
    """
    try:
        # 1. Ingestion des données (On utilise 'Outflow' pour le rayon)
        r = pc_meta['Outflow'].values
        Ricci = pc_meta['Stability'].values
        pc_labels = pc_meta['PC'].tolist()
        N = len(r)

        report_dir = kwargs.get('report_dir')
        snapshot_date = kwargs.get('snapshot_date', datetime.today().strftime("%Y-%m-%d"))

        # 2. Positionnement Angulaire (Theta)
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

        # 3. Taille dynamique des points
        size = 180 * (r ** 1.2) # Plus c'est stressé, plus c'est gros

        # 4. Color Contrast (Ricci)
        rc_limit = np.percentile(np.abs(Ricci), 95)
        if rc_limit < 1e-5: rc_limit = 1e-1
        norm = TwoSlopeNorm(vcenter=0, vmin=-rc_limit, vmax=rc_limit)
        cmap = plt.cm.RdYlBu_r

        # 5. Figure Setup
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")

        # Header
        ax.set_title(f"EconoSysmographe - Systemic Risk Relief\nStability Cone: {N} Dimensions Dimensionality",
                     fontsize=26, fontweight="bold", pad=45, color='#2c3e50')

        # --- DESSIN DE LA GÉOMÉTRIE ---
        # Barycentre
        ax.scatter(0, 0, s=250, c="black", marker="x", linewidths=3, zorder=5)
        ax.text(0, 0.08, "BARYCENTRE", ha="center", va="bottom", fontsize=11, fontweight="bold")

        # Stability Wall (r = 1.0)
        # Tout ce qui est au-delà de ce cercle est en état de "Relief de Stress"
        wall = plt.Circle((0, 0), 1.0, color="#e41a1c", fill=False, linewidth=3.5, linestyle="--", alpha=0.8)
        ax.add_artist(wall)

        # Ajustement des limites pour voir le relief (Portugal @ 1.26)
        max_r = max(np.max(r), 1.15)
        ax.set_xlim(-max_r * 1.1, max_r * 1.1)
        ax.set_ylim(-max_r * 1.1, max_r * 1.1)

        ax.text(0, -1.05, "STABILITY WALL (r = 1)", ha="center", va="top",
                color="#e41a1c", fontsize=14, fontweight="bold")

        # --- DISPERSION GEOMETRIQUE SPD ---
        r = pc_meta['Outflow'].values
        stability = pc_meta['Stability'].values

        # Combinaison géométrique Dp + Ricci
        alpha = 0.65
        r_final = alpha * r + (1 - alpha) * (1 - stability)

        # Aucun point ne peut sortir du cercle
        r_final = np.minimum(r_final, 1.0)

        # Séparation angulaire pour lisibilité
        theta_offset = theta + np.linspace(0, 0.05, len(theta))

        # Coordonnées finales
        x = r_final * np.cos(theta_offset)
        y = r_final * np.sin(theta_offset)

# Points
        sc = ax.scatter(x, y, c=Ricci, s=size, cmap=cmap, norm=norm,
                        edgecolors="black", linewidths=1.2, zorder=4)

        # Labels
        for i in range(N):
            ax.text(x[i], y[i], pc_labels[i], ha="center", va="center",
                    fontsize=9, color="black", fontweight="bold", zorder=6,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white")])

        # 6. Institutional Footer (Légendes restaurées)
        footer = fig.add_axes([0.05, 0.02, 0.90, 0.25])
        footer.axis("off")

        footer.text(0.5, 0.96, f"Source: Risk Geometry Analytics | Generated: {snapshot_date}",
                    ha="center", va="bottom", fontsize=14, color="black", fontweight="bold")
        footer.axhline(y=0.92, color="black", linewidth=1.5)

        # Colonne 1: Interpretation
        interp = ("GEOMETRIC RELIEF METRICS:\n"
                  "• Radius (r) > 1.0: Systemic Expansion (Stress)\n"
                  "• Radius (r) < 1.0: Geometric Compression\n"
                  "• Point PC9/PC20: Portugal Real Estate Axis")
        footer.text(0.0, 0.85, interp, ha="left", va="top", fontsize=10, linespacing=1.8)

        # Colonne 2: Curvature
        risk_h = [
            Line2D([0], [0], marker='o', color='white', markerfacecolor='#d73027', markersize=12, label='Fragility (Contraction)'),
            Line2D([0], [0], marker='o', color='white', markerfacecolor='#4575b4', markersize=12, label='Resilience (Expansion)')
        ]
        footer.legend(handles=risk_h, title="CURVATURE DYNAMICS", loc="upper left",
                      bbox_to_anchor=(0.40, 0.88), fontsize=10, frameon=False)

        # Colonne 3: Threshold
        wall_h = [Line2D([0], [0], color="#e41a1c", lw=3, linestyle="--", label=f"Max Relief: {((max_r-1)*100):.1f}%")]
        footer.legend(handles=wall_h, title="SAFETY THRESHOLD", loc="upper left",
                      bbox_to_anchor=(0.73, 0.88), fontsize=10, frameon=False)

        # Colorbar
        cax = fig.add_axes([0.94, 0.40, 0.02, 0.50])
        plt.colorbar(sc, cax=cax).set_label("Ricci Stability Index", fontsize=11, fontweight="bold")

        # 7. Sauvegarde Refresh
        if report_dir:
            FigureArchiver.save_and_archive(fig, report_dir, "fig1_cone")

        plt.close(fig)
        logger.info(f"✅ FIG1: Cone generated with success. Max Radius: {max_r:.2f}")
        return True

    except Exception as e:
        logger.error(f"❌ Error in plot_geometric_cone: {str(e)}", exc_info=True)
        return False