import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from datetime import datetime
import logging

from matplotlib.pyplot import viridis

from src.viz.viz_utils import FigureArchiver

# ---------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)


def plot_geometric_cone(pc_meta, **kwargs):
    try:
        # 1. Données
        r = pc_meta["Outflow"].values
        Ricci = pc_meta["Stability"].values
        pc_labels = pc_meta["PC"].tolist()
        N = len(r)

        report_dir = kwargs.get("report_dir")
        snapshot_date = kwargs.get("snapshot_date", datetime.today().strftime("%Y-%m-%d"))

        # 2. Angles
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

        # 3. Taille de base
        size = 180 * (r ** 1.2)

        # 4. Colorimétrie
        rc_limit = np.percentile(np.abs(Ricci), 95)
        if rc_limit < 1e-5:
            rc_limit = 1e-1
        norm = TwoSlopeNorm(vcenter=0, vmin=-rc_limit, vmax=rc_limit)
        cmap = plt.cm.viridis

        # 5. Figure
        fig = plt.figure(figsize=(16, 22), facecolor="white")
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")

        ax.set_title(
            f"Systemic Risk Geometry — Stability Cone ({N} Dimensions)",
            fontsize=26, fontweight="bold", pad=45, color="#2c3e50"
        )

        entropy = pc_meta["Shannon"].iloc[0]
        subtitle = f"Entropy: {entropy:.2f}"
        ax.text(
            0.5, 1.02,
            subtitle,
            ha="center", va="bottom",
            fontsize=14, color="#2c3e50",
            transform=ax.transAxes
        )

        # Barycentre
        ax.scatter(0, 0, s=250, c="black", marker="x", linewidths=3, zorder=5)
        ax.text(0, 0.08, "BARYCENTRE", ha="center", va="bottom",
                fontsize=11, fontweight="bold")

        # Mur de stabilité
        wall = plt.Circle((0, 0), 1.0, color="#c0392b",
                          fill=False, linewidth=2.5, linestyle="--", alpha=0.9)
        ax.add_artist(wall)
        ax.text(0, -1.05, "STABILITY WALL (r = 1)",
                ha="center", va="top",
                color="#c0392b", fontsize=14, fontweight="bold")

        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)

        # 6. Géométrie SPD
        stability = pc_meta["Stability"].values
        alpha = 0.65
        r_final = alpha * r + (1 - alpha) * (1 - stability)
        r_final = np.minimum(r_final, 0.92)

        # 7. Score de criticité + sélection des 30 plus critiques
        score = 0.6 * (1 - stability) + 0.4 * r
        top_k = 30
        top_idx = np.argsort(score)[-top_k:]

        r_final = r_final[top_idx]
        Ricci = Ricci[top_idx]
        pc_labels = [pc_labels[i] for i in top_idx]
        theta = theta[top_idx]
        size = size[top_idx]
        N = len(top_idx)

        # Outliers (top 5)
        outlier_idx_local = np.argsort(score[top_idx])[-5:]
        outlier_mask = np.zeros(N, dtype=bool)
        outlier_mask[outlier_idx_local] = True
        size[outlier_mask] *= 1.8

        # 8. Coordonnées
        theta_offset = theta + np.linspace(0, 0.05, N)
        x = r_final * np.cos(theta_offset)
        y = r_final * np.sin(theta_offset)

        # Points
        sc = ax.scatter(
            x, y,
            c=Ricci,
            s=size,
            cmap=cmap,
            norm=norm,
            edgecolors="black",
            linewidths=1.2,
            zorder=4
        )

        # Labels seulement pour les outliers
        label_r = r_final * 1.03
        label_x = label_r * np.cos(theta_offset)
        label_y = label_r * np.sin(theta_offset)

        for i in range(N):
            if not outlier_mask[i]:
                continue
            ax.text(
                label_x[i], label_y[i],
                pc_labels[i],
                ha="center", va="center",
                fontsize=10, color="black", fontweight="bold",
                zorder=6,
                path_effects=[
                    pe.withStroke(linewidth=3, foreground="white"),
                    pe.Normal()
                ]
            )

        # Footer
        footer = fig.add_axes([0.05, 0.02, 0.90, 0.25])
        footer.axis("off")

        footer.text(
            0.5, 0.96,
            f"Source: Risk Geometry Analytics | Generated: {snapshot_date}",
            ha="center", va="bottom",
            fontsize=14, color="black", fontweight="bold"
        )
        footer.axhline(y=0.92, color="black", linewidth=1.5)

        interp = (
            "GEOMETRIC RELIEF METRICS:\n"
            "• r = 1.0 : Stability Wall (maximum geometric relief)\n"
            "• r < 1.0 : Diversification / Compression\n"
            "• PC labels: only top outliers shown\n"
            "• Color scale: Ricci curvature (blue = resilient, yellow = fragile)"
        )
        footer.text(0.0, 0.85, interp,
                    ha="left", va="top", fontsize=10, linespacing=1.8)

        risk_h = [
            Line2D([0], [0], marker="o", color="white",
                   markerfacecolor="#d73027", markersize=12,
                   label="Fragility (Contraction)"),
            Line2D([0], [0], marker="o", color="white",
                   markerfacecolor="#4575b4", markersize=12,
                   label="Resilience (Expansion)")
        ]
        footer.legend(
            handles=risk_h,
            title="CURVATURE DYNAMICS",
            loc="upper left",
            bbox_to_anchor=(0.40, 0.88),
            fontsize=10,
            frameon=False
        )

        wall_h = [
            Line2D([0], [0], color="#c0392b", lw=3, linestyle="--",
                   label="Stability Wall (r = 1)")
        ]
        footer.legend(
            handles=wall_h,
            title="SAFETY THRESHOLD",
            loc="upper left",
            bbox_to_anchor=(0.73, 0.88),
            fontsize=10,
            frameon=False
        )

        cax = fig.add_axes([0.94, 0.40, 0.02, 0.50])
        plt.colorbar(sc, cax=cax).set_label(
            "Ricci Stability Index",
            fontsize=11, fontweight="bold"
        )

        if report_dir:
            FigureArchiver.save_and_archive(fig, report_dir, "fig1_cone")

        plt.close(fig)
        logger.info("✅ FIG1: Cone generated with success.")
        return True

    except Exception as e:
        logger.error(f"❌ Error in plot_geometric_cone: {str(e)}", exc_info=True)
        return False
