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
    Supports 100 series and aligns with the Risk Geometry Map layout.
    """
    try:
        # 1. Data Processing
        Dp = pc_meta['Dp'].values
        Ricci = pc_meta['Stability'].values
        pc_labels = pc_meta['PC'].tolist()
        N = len(Dp)

        # Secure extraction of optional parameters
        save_path = kwargs.get('save_path', None)
        report_dir = kwargs.get('report_dir')
        snapshot_date = kwargs.get('snapshot_date', datetime.today().strftime("%Y-%m-%d"))

        # --- DIFFERENTIAL RELIEF CORRECTION (THE "BREATH" FIX) ---
        # 1. We switch to differential mapping to reveal the 0.4% variance
        dp_min, dp_max = np.min(Dp), np.max(Dp)
        dp_range = dp_max - dp_min

        if dp_range > 1e-7:
            # We map the relative spread [min, max] to the visual radius [0.15, 0.95]
            # This forces the most stable PC to the center and the most stressed to the wall
            r_linear = 0.15 + 0.80 * ((Dp - dp_min) / dp_range)
        else:
            r_linear = np.ones(N) * 0.5 # Fallback for uniform data

        # 2. Riemannian expansion to avoid overcrowding near the wall
        r = np.power(r_linear, 0.8)

        # 3. Dynamic size for 93 points (Smaller scale to prevent overlaps)
        survival = 1 - r
        size = 450 * (1 / (survival + 0.2))
        size = np.clip(size, 80, 550)

        # 4. RESTORATION OF THETA (Angular placement for 93 PC)
        # This defines the circular distribution around the Barycentre
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

        # --- RICCI COLOR CONTRAST (THE "STRETCH" FIX) ---
        # Your Ricci values are huge (-5e10). We must use a robust percentile
        # to ensure PC4, PC5 etc. aren't just white points.
        rc_limit = np.percentile(np.abs(Ricci), 90)
        if rc_limit < 1e-5: rc_limit = 1e-3

        norm = TwoSlopeNorm(vcenter=0, vmin=-rc_limit, vmax=rc_limit)
        cmap = plt.cm.seismic

        # 2. Figure Setup (Institutional Layout)
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")

        # Upper Title
        ax.set_title(f"EconoSysmographe - MVP2, 100 Millions Calculus\nStability Cone: Singularities & Topological Walls",
                     fontsize=26, fontweight="bold", pad=45)

        # 3. Drawing the Geometry
        # Central Barycentre
        ax.scatter(0, 0, s=250, c="black", marker="x", linewidths=3, zorder=5)
        ax.text(0, 0.08, "BARYCENTRE", ha="center", va="bottom", 
                fontsize=11, fontweight="bold", color="black")

        # Stability Wall (r = 1)
        wall = plt.Circle((0, 0), 1, color="#e41a1c", fill=False, linewidth=3.5, linestyle="--", alpha=0.8)
        ax.add_artist(wall)

        # --- CRITICAL: Set limits to ensure the circle is not clipped ---
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)

        ax.text(0, -1.15, "STABILITY WALL (r = 1)", ha="center", va="top", 
                color="#e41a1c", fontsize=15, fontweight="bold")

        # Data Points (Cartesian conversion)
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        sc = ax.scatter(x, y, c=Ricci, s=size, cmap=cmap, norm=norm, 
                        edgecolors="black", linewidths=1.2, zorder=4)

        # PC Labels with contrast handling
        for i in range(N):
            point_color = cmap(norm(float(Ricci[i])))
            lum = 0.21 * point_color[0] + 0.72 * point_color[1] + 0.07 * point_color[2]
            text_col = "white" if lum < 0.5 else "black"
            
            ax.text(x[i], y[i], pc_labels[i], ha="center", va="center", 
                    fontsize=9, color=text_col, fontweight="bold", zorder=6,
                    path_effects=[pe.withStroke(linewidth=2, foreground="black" if text_col=="white" else "white")])

        # 4. Institutional Footer
        footer = fig.add_axes([0.05, 0.02, 0.90, 0.25])
        footer.axis("off")

        # Centered Source Line
        gen_date = snapshot_date or datetime.today().strftime("%Y-%m-%d")
        footer.text(0.5, 0.96, f"Source: Risk Geometry Analytics | System Stability Metrics | Generated: {gen_date}", 
                    ha="center", va="bottom", fontsize=14, color="black", fontweight="bold")
        
        footer.axhline(y=0.92, color="black", linewidth=1.5)

        # Legend Columns
        # Column 1: Stability Interpretation
        interpretation_text = (
            "GEOMETRIC STABILITY METRICS:\n"
            "• Radius (r) → 0: Maximum Stability (Geometric Rest)\n"
            "• Radius (r) → 1: Maximum Stress (Singularity Wall)\n"
            "• PC Position: Relative distance to Systemic Collapse"
        )
        footer.text(0.0, 0.85, interpretation_text, ha="left", va="top", fontsize=10, linespacing=1.8)

        # Column 2: Ricci Curvature Legend
        risk_h = [
            Line2D([0], [0], marker='o', color='white', markerfacecolor='#b2182b', markersize=12, label='Fragility (Contraction)'),
            Line2D([0], [0], marker='o', color='white', markerfacecolor='#f7f7f7', markersize=12, label='Neutral (Equilibrium)'),
            Line2D([0], [0], marker='o', color='white', markerfacecolor='#2166ac', markersize=12, label='Resilience (Expansion)')
        ]
        footer.legend(handles=risk_h, title="CURVATURE DYNAMICS", loc="upper left", 
                      bbox_to_anchor=(0.40, 0.88), fontsize=10, frameon=False)

        # Column 3: The Wall definition
        wall_h = [Line2D([0], [0], color="#e41a1c", lw=3, linestyle="--", label="Critical Singularity Wall")]
        footer.legend(handles=wall_h, title="SAFETY THRESHOLD", loc="upper left", 
                      bbox_to_anchor=(0.73, 0.88), fontsize=10, frameon=False)

        # Colorbar integrated on the side of the footer for technical precision
        cax = fig.add_axes([1.0, 0.38, 0.02, 0.54])
        cbar = plt.colorbar(sc, cax=cax)
        cbar.set_label("Ricci Curvature Value", fontsize=11, fontweight="bold")

        logger.info("Institutional Geometric Cone plot generated successfully.")

        if save_path: # save_path ici devient le report_dir pour plus de clarté
            from src.viz.viz_utils import FigureArchiver
            FigureArchiver.save_and_archive(fig, report_dir, "fig1_cone")
            plt.close(fig)
        return True

    except Exception as e:
        logger.error(f"Error in plot_geometric_cone: {str(e)}", exc_info=True)
        return None, None