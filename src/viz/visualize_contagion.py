import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import matplotlib.patheffects as pe
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

handler = logging.FileHandler("contagion_graph.log")
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


def plot_contagion_graph(
    contagion_matrix,
    twist_values,
    pc_labels=None,
    title="Contagion Graph – Latest Snapshot",
    snapshot_date=None,
    edge_threshold_ratio=0.25,
    node_size_scale=1200,
    edge_width_scale=6,
    min_node_size=300,
    max_node_size=2600,
    min_edge_width=0.6,
    max_edge_width=10,
    layout_iterations=400,
    cmap="seismic"
):
    """
    Institution‑ready contagion graph visualization.
    """

    try:
        C = np.array(contagion_matrix, dtype=float)
        twist = np.array(twist_values, dtype=float)

        if C.shape[0] != C.shape[1]:
            raise ValueError("Contagion matrix must be square.")

        N = C.shape[0]
        if len(twist) != N:
            raise ValueError("Twist vector length must match matrix size.")

        if pc_labels is None:
            pc_labels = [f"PC{i+1}" for i in range(N)]

        # ---------------------------------------------------------------
        # Node sizes based on outflow
        # ---------------------------------------------------------------
        outflow = np.sum(C, axis=1)
        node_sizes = node_size_scale * (outflow / (np.max(outflow) + 1e-6))
        node_sizes = np.clip(node_sizes, min_node_size, max_node_size)

        # ---------------------------------------------------------------
        # Edge filtering
        # ---------------------------------------------------------------
        max_val = np.max(C)
        threshold = edge_threshold_ratio * max_val
        
        # ---------------------------------------------------------------
        # Build graph with top-k edges per node (strongest contagion)
        # ---------------------------------------------------------------
        G = nx.DiGraph()
        top_k = 3  # keep only top 3 outgoing contagion links per node
    
        for i in range(N):
            G.add_node(i, label=pc_labels[i], twist=twist[i], size=node_sizes[i])
    
        for i in range(N):
            # sort outgoing edges by strength
            row = C[i, :]
            idx_sorted = np.argsort(row)[::-1]  # descending
            count = 0
            for j in idx_sorted:
                if row[j] <= 0:
                    break
                if count >= top_k:
                    break
                weight = row[j]
                width = edge_width_scale * (weight / (max_val + 1e-6))
                width = np.clip(width, min_edge_width, max_edge_width)
                G.add_edge(i, j, weight=weight, width=width)
                count += 1
    
        # ---------------------------------------------------------------
        # Improved layout (higher repulsion, more iterations)
        # ---------------------------------------------------------------
        pos = nx.circular_layout(G)
        

        # ---------------------------------------------------------------
        # Plotting
        # ---------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(14, 14))
        ax.set_title(title, fontsize=18, fontweight="bold")

        if snapshot_date is not None:
            ax.text(
                0.5, 1.03,
                f"Snapshot Date: {snapshot_date}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=11,
                color="gray"
            )

        # ---------------------------------------------------------------
        # Torsion color normalization
        # ---------------------------------------------------------------
        tw_min = float(np.min(twist))
        tw_max = float(np.max(twist))

        if tw_min >= 0:
            vmin = -1e-6
            vmax = tw_max
        elif tw_max <= 0:
            vmin = tw_min
            vmax = 1e-6
        else:
            vmin = tw_min
            vmax = tw_max

        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
        node_colors = plt.colormaps.get_cmap(cmap)(norm(twist))

        # ---------------------------------------------------------------
        # Draw nodes
        # ---------------------------------------------------------------
        nx.draw_networkx_nodes(
            G,
            pos,
            node_size=node_sizes,
            node_color=node_colors,
            edgecolors="black",
            linewidths=1.0,
            ax=ax
        )

        # ---------------------------------------------------------------
        # Draw edges (stronger visibility)
        # ---------------------------------------------------------------
        widths = [G[u][v]["width"] for u, v in G.edges()]
        nx.draw_networkx_edges(
            G,
            pos,
            width=widths,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=18,
            edge_color="gray",
            alpha=0.75,
            ax=ax
        )

        # ---------------------------------------------------------------
        # Labels (centered + halo)
        # ---------------------------------------------------------------
        for i, (x, y) in pos.items():
            label = pc_labels[i]
            ax.text(
                x, y,
                label,
                fontsize=10,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=1.8, foreground="black")]
            )

        # ---------------------------------------------------------------
        # Colorbar
        # ---------------------------------------------------------------
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
        cbar.set_label("Torsion (Twist)", fontsize=12)

        # ---------------------------------------------------------------
        # Interpretation box
        # ---------------------------------------------------------------
        text = (
            "Blue = Negative torsion (misalignment, instability)\n"
            "White = Neutral twist\n"
            "Red = Positive torsion (alignment, stabilizing influence)\n\n"
            "Thick arrows = strong contagion channels\n"
            "Large nodes = high outflow (shock emitters)"
        )

        ax.text(
            0.02, -0.10,
            text,
            transform=ax.transAxes,
            fontsize=11,
            ha="left",
            va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray")
        )

        ax.axis("off")

        logger.info("Institutional contagion graph generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_contagion_graph: {str(e)}")
        raise
