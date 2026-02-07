import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import logging

# ---------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

handler = logging.FileHandler("contagion_graph.log")
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)

# ---------------------------------------------------------------------
# Contagion graph plotting function
# ---------------------------------------------------------------------
def plot_contagion_graph(
    contagion_matrix,
    twist_values,
    pc_labels=None,
    title="Contagion Graph",
    edge_threshold_ratio=0.05,
    node_size_scale=800,
    edge_width_scale=5,
    min_node_size=100,
    max_node_size=2000,
    min_edge_width=0.2,
    max_edge_width=8,
    layout_iterations=200,
    cmap="seismic"
):
    """
    Contagion graph visualization (MVP2).

    Parameters
    ----------
    contagion_matrix : array-like (NxN)
        Directional contagion intensities between PCs.
    twist_values : array-like (N)
        Torsion values for each PC (node color).
    pc_labels : list of str, optional
        Names of PCs. If None, auto-generated.
    title : str
        Title of the graph.
    edge_threshold_ratio : float
        Ratio of max edge weight used as threshold.
    node_size_scale : float
        Scaling factor for node sizes.
    edge_width_scale : float
        Scaling factor for edge widths.
    min_node_size, max_node_size : float
        Bounds for node sizes.
    min_edge_width, max_edge_width : float
        Bounds for edge widths.
    layout_iterations : int
        Number of iterations for the spring layout.
    cmap : str
        Matplotlib colormap for torsion.

    Returns
    -------
    fig, ax : matplotlib figure and axes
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

        # -----------------------------------------------------------------
        # Compute node sizes (outflow)
        # -----------------------------------------------------------------
        outflow = np.sum(C, axis=1)
        node_sizes = node_size_scale * (outflow / (np.max(outflow) + 1e-6))
        node_sizes = np.clip(node_sizes, min_node_size, max_node_size)

        # -----------------------------------------------------------------
        # Edge filtering
        # -----------------------------------------------------------------
        max_val = np.max(C)
        threshold = edge_threshold_ratio * max_val

        # -----------------------------------------------------------------
        # Build graph
        # -----------------------------------------------------------------
        G = nx.DiGraph()

        for i in range(N):
            G.add_node(i, label=pc_labels[i], twist=twist[i], size=node_sizes[i])

        for i in range(N):
            for j in range(N):
                if C[i, j] > threshold:
                    width = edge_width_scale * (C[i, j] / max_val)
                    width = np.clip(width, min_edge_width, max_edge_width)
                    G.add_edge(i, j, weight=C[i, j], width=width)

        # -----------------------------------------------------------------
        # Layout
        # -----------------------------------------------------------------
        pos = nx.spring_layout(G, iterations=layout_iterations, seed=42)

        # -----------------------------------------------------------------
        # Plotting
        # -----------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.set_title(title, fontsize=16, fontweight="bold")

        tw_min = float(np.min(twist))
        tw_max = float(np.max(twist))

        # Garantir vmin < 0 < vmax pour TwoSlopeNorm
        if tw_min >= 0:
            # tout positif → on force un vmin légèrement négatif
            vmin = -1e-6
            vmax = tw_max
        elif tw_max <= 0:
            # tout négatif → on force un vmax légèrement positif
            vmin = tw_min
            vmax = 1e-6
        else:
            # cas normal : twist traverse zéro
            vmin = tw_min
            vmax = tw_max
        
        # Node colors (torsion)
        norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
        node_colors = plt.colormaps.get_cmap(cmap)(norm(twist))

        # Draw nodes
        nx.draw_networkx_nodes(
            G,
            pos,
            node_size=node_sizes,
            node_color=node_colors,
            edgecolors="black",
            linewidths=0.8,
            ax=ax
        )

        # Draw edges
        widths = [G[u][v]["width"] for u, v in G.edges()]
        nx.draw_networkx_edges(
            G,
            pos,
            width=widths,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=12,
            edge_color="gray",
            ax=ax
        )

        # Labels
        labels = {i: pc_labels[i] for i in range(N)}
        nx.draw_networkx_labels(G, pos, labels, font_size=9, ax=ax)

        # Colorbar for torsion
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
        cbar.set_label("Torsion (Twist)", fontsize=12)

        ax.axis("off")

        logger.info("Contagion graph generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_contagion_graph: {str(e)}")
        raise
