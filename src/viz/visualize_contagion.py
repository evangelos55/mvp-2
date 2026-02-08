import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

def plot_contagion_circle(
    contagion_matrix,
    twist_values,
    pc_labels=None,
    title="Contagion Graph – Circular Layout",
    snapshot_date=None,
    node_size_scale=1400,
    min_node_size=300,
    max_node_size=2600,
    edge_width_scale=8,
    min_edge_width=0.6,
    max_edge_width=12,
    cmap="seismic"
):
    """
    Circular contagion graph (no top-10, no red arrows).
    Stretched circle for better readability.
    """
    try:
        C = np.array(contagion_matrix, dtype=float)
        twist = np.array(twist_values, dtype=float)
        N = C.shape[0]

        if pc_labels is None:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        outflow = np.sum(C, axis=1)
        node_sizes = node_size_scale * (outflow / (np.max(outflow) + 1e-6))
        node_sizes = np.clip(node_sizes, min_node_size, max_node_size)

        G = nx.DiGraph()
        for i in range(N):
            G.add_node(i, label=pc_labels[i], twist=twist[i], size=node_sizes[i])

        for i in range(N):
            for j in range(N):
                if C[i, j] > 0:
                    G.add_edge(i, j, weight=C[i, j])

        max_val = np.max(C)

        # Stretched circular layout
        pos = nx.circular_layout(G, scale=4.0)

        fig, ax = plt.subplots(figsize=(16, 16))
        ax.set_title(title, fontsize=20, fontweight="bold")
        
        generation_date = datetime.today().strftime("%Y-%m-%d")
        ax.text(
                0.50, -0.12,
                f"Figure generated: {generation_date}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=12,
                color="gray"
            )

        if snapshot_date is not None:
            ax.text(
                0.5, 1.04,
                f"Snapshot Date: {snapshot_date}",
                transform=ax.transAxes,
                ha="center",
                fontsize=11,
                color="gray"
            )

        # Torsion color normalization
        tw_min, tw_max = float(np.min(twist)), float(np.max(twist))
        if tw_min >= 0:
            vmin, vmax = -1e-6, tw_max
        elif tw_max <= 0:
            vmin, vmax = tw_min, 1e-6
        else:
            vmin, vmax = tw_min, tw_max

        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
        node_colors = plt.colormaps.get_cmap(cmap)(norm(twist))

        # Propagation legend (edge thickness)
        ax.text(
             0.01, 0.01,
            "Propagation Strength:\n"
            "• Thick arrows = strong contagion\n"
            "• Thin arrows = weak contagion\n"
            "• Gray = background propagation",
            transform=ax.transAxes,
            fontsize=14,
            ha="left",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray")
        )
        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            edgecolors="black",
            linewidths=1.0,
            ax=ax
        )

        # Draw edges (gray)
        for u, v, w in G.edges(data="weight"):
            width = edge_width_scale * (w / max_val)
            width = np.clip(width, min_edge_width, max_edge_width)

            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                width=width,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=14,
                edge_color="lightgray",
                alpha=0.4,
                ax=ax
            )

        # Node labels
        for i, (x, y) in pos.items():
            ax.text(
                x, y,
                pc_labels[i],
                fontsize=11,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2.0, foreground="black")]
            )

        # Torsion colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
        cbar.set_label("Torsion (Twist)", fontsize=12)

        # Interpretation block
        ax.text(
            0.7, 0.01,
            "Interpretation:\n"
            "• Node size = total outflow (shock emission)\n"
            "• Node color = torsion (local geometric stress)\n"
            "• Dense arrows = high systemic coupling\n"
            "• Blue nodes near center = stable emitters\n"
            "• Dark blue nodes with many arrows = stress amplifiers",
            transform=ax.transAxes,
            fontsize=14,
            ha="center",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray")
        )

        ax.axis("off")

        logger.info("Contagion circle graph generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_contagion_circle: {e}", exc_info=True)
        raise


def plot_contagion_force(
    contagion_matrix,
    twist_values,
    pc_labels=None,
    title="Contagion Graph – Force Layout",
    snapshot_date=None,
    node_size_scale=1400,
    min_node_size=300,
    max_node_size=2600,
    edge_width_scale=8,
    min_edge_width=0.6,
    max_edge_width=12,
    cmap="seismic"
):
    """
    Force-directed contagion graph.
    Reveals clusters, feedback loops, and structural couplings.
    """
    try:
        C = np.array(contagion_matrix, dtype=float)
        twist = np.array(twist_values, dtype=float)
        N = C.shape[0]

        if pc_labels is None:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        outflow = np.sum(C, axis=1)
        node_sizes = node_size_scale * (outflow / (np.max(outflow) + 1e-6))
        node_sizes = np.clip(node_sizes, min_node_size, max_node_size)

        G = nx.DiGraph()
        for i in range(N):
            G.add_node(i, label=pc_labels[i], twist=twist[i], size=node_sizes[i])

        for i in range(N):
            for j in range(N):
                if C[i, j] > 0:
                    G.add_edge(i, j, weight=C[i, j])

        max_val = np.max(C)

        # Force-directed layout
        pos = nx.spring_layout(G, k=1.8, iterations=200)

        fig, ax = plt.subplots(figsize=(16, 16))
        ax.set_title(title, fontsize=20, fontweight="bold")

        if snapshot_date is not None:
            ax.text(
                0.5, 1.04,
                f"Snapshot Date: {snapshot_date}",
                transform=ax.transAxes,
                ha="center",
                fontsize=11,
                color="gray"
            )

        generation_date = datetime.today().strftime("%Y-%m-%d")
        ax.text(
            0.98, -0.12,
            f"Figure generated: {generation_date}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            color="gray"
        )

        # Torsion color normalization
        tw_min, tw_max = float(np.min(twist)), float(np.max(twist))
        if tw_min >= 0:
            vmin, vmax = -1e-6, tw_max
        elif tw_max <= 0:
            vmin, vmax = tw_min, 1e-6
        else:
            vmin, vmax = tw_min, tw_max

        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
        node_colors = plt.colormaps.get_cmap(cmap)(norm(twist))

        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            edgecolors="black",
            linewidths=1.0,
            ax=ax
        )

        # Draw edges (gray)
        for u, v, w in G.edges(data="weight"):
            width = edge_width_scale * (w / max_val)
            width = np.clip(width, min_edge_width, max_edge_width)

            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                width=width,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=14,
                edge_color="lightgray",
                alpha=0.4,
                ax=ax
            )

        # Node labels
        for i, (x, y) in pos.items():
            ax.text(
                x, y,
                pc_labels[i],
                fontsize=11,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2.0, foreground="black")]
            )

        # Torsion colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
        cbar.set_label("Torsion (Twist)", fontsize=12)

        ax.axis("off")

        logger.info("Contagion force graph generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_contagion_force: {e}", exc_info=True)
        raise
