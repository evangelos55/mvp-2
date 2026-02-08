import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import logging


# ---------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

handler = logging.FileHandler("geometric_cone.log")
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


# ---------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------
def plot_geometric_cone(Dp, Ricci, pc_labels=None, title="Cone de Evangelos (Radial View)"):
    """
    Radial geometric cone visualization (MVP2).

    Parameters
    ----------
    Dp : array-like
        Geodesic distances for each principal component.
    Ricci : array-like
        Ricci curvature values for each principal component.
    pc_labels : list of str, optional
        Labels for each PC (e.g., ["PC1", "PC2", ...]).
        If None, labels are generated automatically.
    title : str
        Title of the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    
    try:
        # Convert inputs to numpy arrays
        Dp = np.array(Dp, dtype=float)
        Ricci = np.array(Ricci, dtype=float)

        if len(Dp) != len(Ricci):
            raise ValueError("Dp and Ricci must have the same length.")

        N = len(Dp)

        # Auto-generate labels if needed
        if pc_labels is None:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        # -----------------------------------------------------------------
        # Normalize radius (strict normalization: wall = 1)
        # -----------------------------------------------------------------
        Dp_max = np.max(Dp)
        if Dp_max <= 0:
            raise ValueError("Dp_max must be positive.")

        r = Dp / Dp_max  # normalized radius in [0, 1]

        # -----------------------------------------------------------------
        # Survival distance and point size (larger = near wall)
        # -----------------------------------------------------------------
        survival = 1 - r
        eps = 1e-6
        size = 300 * (1 / (survival + eps))
        size = np.clip(size, 20, 800)

        # -----------------------------------------------------------------
        # Angular placement
        # -----------------------------------------------------------------
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)

        # Ricci color mapping (diverging palette)
        # Normalisation Ricci pour TwoSlopeNorm
        rc_min = float(np.min(Ricci))
        rc_max = float(np.max(Ricci))

        if rc_min >= 0:
        # tout positif → forcer un vmin légèrement négatif
            vmin = -1e-6
            vmax = rc_max
        elif rc_max <= 0:
        # tout négatif → forcer un vmax légèrement positif
            vmin = rc_min
            vmax = 1e-6
        else:
        # cas normal : Ricci traverse zéro
            vmin = rc_min
            vmax = rc_max

        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
        cmap = plt.cm.seismic

        # Convert polar → Cartesian
        x = r * np.cos(theta)
        y = r * np.sin(theta)

        # -----------------------------------------------------------------
        # Plotting
        # -----------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_aspect("equal")

        ax.text(0, 0.08, "Barycentre", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.scatter(0, 0, s=200, c="black", marker="x", linewidths=2)

        # Outer stability wall
        wall = plt.Circle((0, 0), 1, color="red", fill=False, linewidth=1.5)
        ax.add_artist(wall)
        ax.text(0, -1.20, "The Wall (r = 1)",
        ha="center", va="bottom", color="red", fontsize=14)

        # Scatter points
        sc = ax.scatter(
            x, y,
            c=Ricci,
            s=size,
            cmap=cmap,
            norm=norm,
            edgecolors="black",
            linewidths=0.5
        )

        # Labels
        import matplotlib.patheffects as pe

        for i in range(N):
            # Ensure Ricci value is a float
            value = float(Ricci[i])

            # Get RGBA color from colormap
            point_color = cmap(norm(value))

            # Compute luminance to detect dark vs light colors
            luminance = (
                0.2126 * point_color[0] +
                0.7152 * point_color[1] +
                0.0722 * point_color[2]
            )

            # Choose text color based on luminance
            text_color = "white" if luminance < 0.5 else "black"

            # Draw centered label with halo for readability
            ax.text(
                x[i],
                y[i],
                pc_labels[i],
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
                fontweight="bold",
                path_effects=[
                    pe.withStroke(
                        linewidth=1.2,
                        foreground="black" if text_color == "white" else "white"
                    )
                ]
            )


        interpretation_text = (
                "Interpretation:\n"
                "• r close to 0 → geometric stability (low stress)\n"
                "• 0 < r < 1 → increasing stress as components move outward\n"
                "• r = 1 → stability wall reached (distress = maximum stress)"
            )

        ax.text(
                0, -1.32,
                interpretation_text,
                ha="center",
                va="top",
                fontsize=9,
                bbox=dict(
                    boxstyle="round,pad=0.4",
                    facecolor="white",
                    edgecolor="gray",
                    alpha=0.85
                    )
            )
        from datetime import datetime
        publication_date = datetime.today().strftime("%Y-%m-%d")
        ax.text(
                0.5, 1.05,
                f"Published: {publication_date}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="gray"
            )

        # Remove axes
        ax.axis("off")

        # Title
        ax.set_title(title, fontsize=16, fontweight="bold")

        # Colorbar
        cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
        cbar.set_label("Ricci Curvature (Fragility ↔ Resilience)", fontsize=12)

        logger.info("Geometric cone plot generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_geometric_cone: {str(e)}")
        raise
