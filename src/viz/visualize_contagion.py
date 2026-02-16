import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# ------------------------------------------------------------
# Internal helper to maintain consistent footer across all plots
# ------------------------------------------------------------
def _draw_institutional_footer(fig, snapshot_date, n_active):
    """Adds the Bloomberg-style footer to the figure."""
    footer = fig.add_axes([0.05, 0.05, 0.90, 0.25])
    footer.axis("off")

    gen_date = snapshot_date or datetime.today().strftime("%Y-%m-%d")
    footer.text(0.5, 0.96, f"Source: Risk Geometry Analytics | Contagion Dynamics ({n_active} Series) | Generated: {gen_date}", 
                ha="center", va="bottom", fontsize=14, color="black", fontweight="bold")
    footer.axhline(y=0.92, color="black", linewidth=1.5)

    # Column 1: Network Interpretation
    interp_text = (
        "NETWORK INTERPRETATION:\n"
        "• Node Size → Systemic Outflow (Shock Potential)\n"
        "• Edge Density → Structural Coupling Strength\n"
        "• Node Color → Geometric Torsion (Local Stress)"
    )
    footer.text(0.0, 0.85, interp_text, ha="left", va="top", fontsize=10, linespacing=1.8)

    # Column 2: Torsion Legend
    risk_h = [
        Line2D([0], [0], marker='o', color='white', markerfacecolor='#b2182b', markersize=12, label='High Torsion (Stress)'),
        Line2D([0], [0], marker='o', color='white', markerfacecolor='#f7f7f7', markersize=12, label='Neutral State'),
        Line2D([0], [0], marker='o', color='white', markerfacecolor='#2166ac', markersize=12, label='Low Torsion (Stable)')
    ]
    footer.legend(handles=risk_h, title="GEOMETRIC TORSION (TWIST)", loc="upper left", 
                  bbox_to_anchor=(0.42, 0.88), fontsize=10, frameon=False)

    # Column 3: Flux Scale
    flux_h = [Line2D([0], [0], color="#444444", lw=4, alpha=0.4, label="Inter-PC Contagion Link")]
    footer.legend(handles=flux_h, title="PROPAGATION FLUX", loc="upper left", 
                  bbox_to_anchor=(0.75, 0.88), fontsize=10, frameon=False)

# ------------------------------------------------------------
# Main Entry Points
# ------------------------------------------------------------
def plot_contagion_circle(contagion_matrix, twist_values, pc_labels=None, title="CONTAGION NETWORK DENSITY (CIRCLE)", snapshot_date=None, **kwargs):
    """Institutional Circular Contagion Graph."""
    return _plot_contagion_base(contagion_matrix, twist_values, pc_labels, title, snapshot_date, layout="circle", **kwargs)

def plot_contagion_force(contagion_matrix, twist_values, pc_labels=None, title="CONTAGION NETWORK DENSITY (FORCE)", snapshot_date=None, **kwargs):
    """Institutional Force-Directed Contagion Graph."""
    return _plot_contagion_base(contagion_matrix, twist_values, pc_labels, title, snapshot_date, layout="force", **kwargs)

# ------------------------------------------------------------
# Shared Base Logic (Fixed for NetworkX zorder issue)
# ------------------------------------------------------------
def _plot_contagion_base(contagion_matrix, twist_values, pc_labels, title, snapshot_date, layout="circle", **kwargs):
    try:
        C = np.array(contagion_matrix, dtype=float)
        twist = np.array(twist_values, dtype=float)
        N = C.shape[0]

        if pc_labels is None:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        # Node scaling based on outflow
        outflow = np.sum(C, axis=1)
        node_sizes = 1400 * (outflow / (np.max(outflow) + 1e-6))
        node_sizes = np.clip(node_sizes, 300, 2400)

        G = nx.DiGraph()
        for i in range(N):
            G.add_node(i, label=pc_labels[i], twist=twist[i])
            for j in range(N):
                if C[i, j] > 0: G.add_edge(i, j, weight=C[i, j])

        # Figure Setup
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"EconoSysmographe - MVP2, 50 Millions Calculus\nContagion Dynamics: June 2026 Sovereign Liquidity Crisis", 
             fontsize=26, fontweight="bold", pad=45)

        # Layout selection
        if layout == "circle":
            pos = nx.circular_layout(G, scale=4.0)
        else:
            pos = nx.spring_layout(G, k=2.0, iterations=200, seed=42)

        # Normalization for Torsion
        norm = TwoSlopeNorm(vcenter=0, vmin=min(np.min(twist), -1e-6), vmax=max(np.max(twist), 1e-6))
        cmap = plt.colormaps.get_cmap("seismic")

        # Draw Edges first (Background)
        max_w = np.max(C) if np.max(C) > 0 else 1.0
        for u, v, w in G.edges(data="weight"):
            nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=8*(w/max_w), arrowstyle="-|>", 
                                   arrowsize=15, edge_color="#444444", alpha=0.2, ax=ax)

        # Draw Nodes (No explicit zorder to avoid TypeError)
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=cmap(norm(twist)), 
                               edgecolors="black", linewidths=1.0, ax=ax)

        # Labels (Always on top)
        for i, (x, y) in pos.items():
            ax.text(x, y, pc_labels[i], fontsize=9, ha="center", va="center", color="white", 
                    fontweight="bold", path_effects=[pe.withStroke(linewidth=2, foreground="black")])

        # Footer & Colorbar
        _draw_institutional_footer(fig, snapshot_date, N)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cax = fig.add_axes([0.92, 0.38, 0.02, 0.54])
        plt.colorbar(sm, cax=cax).set_label("Torsion Value", fontsize=11, fontweight="bold")

        return fig, ax

    except Exception as e:
        logger.error(f"Error in {layout} plot: {e}", exc_info=True)
        # Return empty objects rather than None to avoid pipeline failure
        return plt.figure(), plt.gca()