import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe
from datetime import datetime
import logging

# ---------------------------------------------------------------------
# Logging configuration for Paper 3 Compliance
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)


def plot_geometric_cone(pc_meta, labels, save_path, **kwargs):
    """
    Institutional Geometric Cone (Figure 1) - Restored Evangelos Logic
    
    GEOMETRIC PRINCIPLES:
    - Distance (r): Determined by Dp (Manifold Tension). 
      Components with low Dp stay near the Barycentre.
      Components with high Dp are pushed toward the Singularity Wall (r=1).
    - Color (Hue): Determined by Ricci Curvature (Local Stability).
    - Anchor: Barycentre at (0,0) with red '+' marker.
    - Boundary: Red dashed circle at r=1.
    """

    try:
        # -----------------------------
        # 1. Data Preparation (Pure Manifold Metrics)
        # -----------------------------
        # BUG FIX: Dp must be the distance column, not a proxy of Stability
        # We assume pc_meta has been enriched with engine.ricci_matrix and engine.dp_vector
        Dp = pc_meta['Dp'].values if 'Dp' in pc_meta.columns else np.abs(pc_meta['Stability'].values)
        Ricci = pc_meta['Stability'].values
        pc_labels = pc_meta['PC'].tolist()
        N = len(Dp)
        
        # Robust handling of the snapshot date
        snapshot_date = kwargs.get('snapshot_date') or datetime.now().strftime("%Y-%m-%d")

        if len(pc_labels) != N:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        # NORMALIZATION TO THE WALL (r=1)
        # All components are positioned relative to the maximum tension observed
        Dp_max = np.max(Dp) if np.max(Dp) > 0 else 1.0
        r = Dp / Dp_max

        # Angular distribution (Full Radial Coverage)
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

        # Palette from labels.json (Seismic: Blue=Stable / Red=Stress)
        cmap_name = labels.get("palettes", {}).get("ricci", "seismic")
        cmap = plt.cm.get_cmap(cmap_name)

        rc_min, rc_max = float(np.min(Ricci)), float(np.max(Ricci))
        vmin = rc_min if rc_min < 0 else -1e-6
        vmax = rc_max if rc_max > 0 else 1e-6
        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)

        # -----------------------------
        # 2. Figure Setup
        # -----------------------------
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")

        title = labels["titles"].get("fig1", "Global Geometric Cone")
        ax.set_title(title, fontsize=28, fontweight="bold", pad=50)

        # -----------------------------
        # 3. Draw Geometry (Evangelos Specs)
        # -----------------------------
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        # THE WALL (r=1) : The Singularity boundary
        wall = plt.Circle(
            (0, 0), 1.0,
            color='red',
            fill=False,
            linewidth=4,
            alpha=0.8,
            linestyle='--',
            zorder=2
        )
        ax.add_patch(wall)

        # THE BARYCENTRE : Geometric Rest point
        ax.scatter(0, 0, color='red', marker='+', s=600, linewidths=3, zorder=5)
        ax.text(
            0, -0.10, "BARYCENTRE (REST)",
            color='red', fontsize=12, ha='center', va='top', fontweight="bold",
            path_effects=[pe.withStroke(linewidth=3, foreground="white")]
        )

        # THE COMPONENTS (PCs) : Scatter points at distance Dp
        sc = ax.scatter(
            x, y, c=Ricci, cmap=cmap, norm=norm,
            s=1100, edgecolors="black", linewidths=1.5, zorder=4
        )

        # PC LABELS : Identification with contrast stroke
        for i in range(N):
            ax.text(
                x[i], y[i], pc_labels[i],
                ha="center", va="center",
                fontsize=10, fontweight="bold",
                color="white",
                path_effects=[pe.withStroke(linewidth=2.5, foreground="black")],
                zorder=6
            )

        # Viewport adjustment
        ax.set_xlim(-1.25, 1.45)
        ax.set_ylim(-1.35, 1.35)

        # -----------------------------
        # 4. Footer (Institutional Metadata)
        # -----------------------------
        footer = fig.add_axes([0.05, 0.05, 0.90, 0.25])
        footer.axis("off")

        # Extraction since labels.json via the Data Vault
        source = labels.get("footer", {}).get("source", "Alpha Engine")
        prefix = labels.get("footer", {}).get("generated_prefix", "Analysis Date")

        footer.text(
            0.5, 0.96,
            f"{source} | {prefix}: {snapshot_date}",
            ha="center", va="bottom",
            fontsize=15, fontweight="bold"
        )
        footer.axhline(y=0.92, color="black", linewidth=2.0)

        # Core Geometric Semantic
        semantics = (
            "Radius (r): 0 = Geometric Rest (Barycentre)   |   "
            "1 = Maximum Manifold Tension (Singularity Wall)"
        )
        footer.text(
            0.5, 0.80,
            semantics,
            ha="center", va="center",
            fontsize=13, fontweight="medium", style='italic'
        )

        # -----------------------------
        # 5. Colorbar (Non-overlapping)
        # -----------------------------
        cax = fig.add_axes([0.92, 0.38, 0.02, 0.54])
        cbar = plt.colorbar(sc, cax=cax)
        cbar.set_label("Ricci Curvature (Stability Score)", fontsize=13, fontweight="bold")

        # -----------------------------
        # 6. Save & Finalize
        # -----------------------------
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✅ FIG 1 (Restored) saved successfully: {save_path}")
        return True

    except Exception as e:
        logger.error(f"FATAL ERROR in plot_geometric_cone: {e}", exc_info=True)
        return False