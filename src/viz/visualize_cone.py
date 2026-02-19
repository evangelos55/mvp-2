import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe
from datetime import datetime
import logging

# ---------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)


def plot_geometric_cone(Dp, Ricci, pc_labels, labels, save_path, snapshot_date=None):
    """
    Institutional Geometric Cone (Figure 1)
    - Radius (Dp): geometric tension / distance (normalized to [0, 1])
    - Color (Ricci): local curvature per PC
    - Fully governed by labels.json and dimension-agnostic.
    """

    try:
        # -----------------------------
        # 1. Data preparation
        # -----------------------------
        Dp = np.array(Dp, dtype=float)
        Ricci = np.array(Ricci, dtype=float)
        N = len(Dp)

        # PC labels must match dimension
        if len(pc_labels) != N:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        # Normalized radius in [0, 1]
        Dp_max = np.max(Dp) if np.max(Dp) > 0 else 1.0
        r = Dp / Dp_max

        # Angular placement
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

        # Ricci palette from labels.json
        cmap_name = labels["palettes"]["ricci"]
        cmap = plt.cm.get_cmap(cmap_name)

        rc_min, rc_max = float(np.min(Ricci)), float(np.max(Ricci))
        vmin = rc_min if rc_min < 0 else -1e-6
        vmax = rc_max if rc_max > 0 else 1e-6
        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)

        # -----------------------------
        # 2. Figure setup
        # -----------------------------
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")

        # Title from labels.json
        title = labels["titles"]["fig1"]
        ax.set_title(title, fontsize=26, fontweight="bold", pad=45)

        # -----------------------------
        # 3. Draw geometry
        # -----------------------------
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        # Points (PCs) on the cone
        sc = ax.scatter(
            x, y, c=Ricci, cmap=cmap, norm=norm,
            s=900, edgecolors="black", linewidths=1.2, zorder=4
        )

        # Stability Wall (r = 1)
        wall = plt.Circle(
            (0, 0), 1.0,
            color='red',
            fill=False,
            linewidth=3,
            alpha=0.9,
            linestyle='--',
            zorder=2
        )

        ax.add_patch(wall)

        # Barycentre (center)
        ax.scatter(0, 0, color='red', marker='+', s=400, linewidths=2.5, zorder=5)
        ax.text(
            0, -0.08, "BARYCENTRE",
            color='red', fontsize=11, ha='center', va='top',
            path_effects=[pe.withStroke(linewidth=2, foreground="white")]
        )

        # PC labels on each point
        for i in range(N):
            ax.text(
                x[i], y[i], pc_labels[i],
                ha="center", va="center",
                fontsize=9, fontweight="bold",
                color="white",
                path_effects=[pe.withStroke(linewidth=2, foreground="black")],
                zorder=6
            )

        # Optional: limit view to slightly beyond r=1
        ax.set_xlim(-1.15, 1.35)
        ax.set_ylim(-1.25, 1.25)

        # -----------------------------
        # 4. Footer (institutional)
        # -----------------------------
        footer = fig.add_axes([0.05, 0.05, 0.90, 0.25])
        footer.axis("off")

        source = labels["footer"]["source"]
        prefix = labels["footer"]["generated_prefix"]
        gen_date = snapshot_date or datetime.today().strftime("%Y-%m-%d")

        # Main source line
        footer.text(
            0.5, 0.96,
            f"{source} | {prefix}: {gen_date}",
            ha="center", va="bottom",
            fontsize=14, fontweight="bold"
        )

        footer.axhline(y=0.92, color="black", linewidth=1.5)

        # Radius legend (Stability Cone semantics)
        footer_text = (
            "Radius (r): 0 = Maximum Stability (Geometric Rest)   |   "
            "1 = Maximum Stress (Singularity Wall)"
        )
        footer.text(
            0.5, 0.80,
            footer_text,
            ha="center", va="center",
            fontsize=11
        )

        # -----------------------------
        # 5. Colorbar (offset from wall)
        # -----------------------------
        # Move the colorbar slightly left so it does not touch the cone wall
        cax = fig.add_axes([0.90, 0.38, 0.02, 0.54])  # x=0.90 instead of 0.92
        cbar = plt.colorbar(sc, cax=cax)
        cbar.set_label("Ricci Curvature", fontsize=11, fontweight="bold")

        # -----------------------------
        # 6. Save
        # -----------------------------
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"FIG1 saved: {save_path}")
        return True

    except Exception as e:
        logger.error(f"Error in plot_geometric_cone: {e}", exc_info=True)
        return False
