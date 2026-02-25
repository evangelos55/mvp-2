import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import logging
import matplotlib.patheffects as pe

logger = logging.getLogger("CorrelationNodes")

def plot_correlation_nodes(contagion_matrix, metrics_df, labels, save_path, snapshot_date):
    """
    Step 10: Systemic Network Graph - MAXIMUM VISIBILITY VERSION.
    - Graph restricted to 50% height to ensure the footer is never hidden.
    - Manual footer injection to bypass axis occlusion.
    """
    try:
        # 1. Setup Network Data
        G = nx.Graph()
        abs_mat = np.abs(np.array(contagion_matrix))
        threshold = np.percentile(abs_mat, 98.5)
        pcs = metrics_df['PC'].tolist()
        for i in range(len(pcs)):
            G.add_node(pcs[i])
            for j in range(i + 1, len(pcs)):
                if abs_mat[i, j] > threshold:
                    G.add_edge(pcs[i], pcs[j], weight=abs_mat[i, j])
        G.remove_nodes_from(list(nx.isolates(G)))

        # 2. Canvas Creation (Institutional 16:20)
        fig = plt.figure(figsize=(16, 20), facecolor='white')

        # --- THE FIX: We push the graph AXIS very high ---
        # [left, bottom, width, height] -> bottom=0.40 (40% space for footer)
        ax = fig.add_axes([0.05, 0.40, 0.90, 0.50])
        ax.axis('off')

        # 3. Network Rendering
        pos = nx.spring_layout(G, k=0.5, iterations=100, seed=42)
        node_colors = [metrics_df[metrics_df['PC'] == n]['Dp'].iloc[0] for n in G.nodes()]
        nodes = nx.draw_networkx_nodes(G, pos, node_size=1600, node_color=node_colors,
                                       cmap='YlOrRd', edgecolors='black', linewidths=2.5, ax=ax)
        nx.draw_networkx_edges(G, pos, alpha=0.45, edge_color='red', width=2.5, ax=ax)

        # Labels with thick white outline
        node_labels = {n: n for n in G.nodes()}
        text_items = nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=11,
                                             font_weight='bold', font_color='black', ax=ax)
        for _, t in text_items.items():
            t.set_path_effects([pe.withStroke(linewidth=4, foreground="white")])

        # 4. Colorbar (Floating)
        cbar_ax = fig.add_axes([0.93, 0.50, 0.02, 0.30])
        fig.colorbar(nodes, cax=cbar_ax, label="Geometric Torsion ($D_p$)")

        # 5. HEADER
        fig.suptitle("FILTERED SYSTEMIC CORRELATION NETWORK\nIsolation of the Minsky Singularity Core (98.5% Threshold)",
                     fontsize=28, fontweight='bold', y=0.96)

        # 6. DEDICATED NETWORK FOOTER HACK
        _add_network_footer_hack(fig, labels, snapshot_date)

        # CRITICAL: Disable tight_layout to prevent it from moving our axes
        plt.savefig(save_path, dpi=300)
        plt.close()

        logger.info(f"✅ FIG10: Network and Footer visibility forced for {snapshot_date}")
        return True

    except Exception as e:
        logger.error(f"💥 Step 10 Failure: {e}", exc_info=True)
        return False

def _add_network_footer_hack(fig, labels, snapshot_date):
    """Specific footer for the Network graph."""
    # We create a new axis at the very bottom
    footer_ax = fig.add_axes([0.05, 0.05, 0.90, 0.30])
    footer_ax.axis("off")
    footer_ax.axhline(y=0.92, color="black", linewidth=2.5)

    source = labels.get('footer', {}).get('source', "Alpha Geometric Engine")
    footer_ax.text(0.5, 0.98, f"Source: {source} | Snapshot: {snapshot_date}",
                   ha="center", va="bottom", fontsize=16, fontweight="bold")

    footer_ax.text(0.0, 0.88, "CONFIDENTIAL: Systemic Contagion Analysis",
                   ha="left", va="top", fontsize=12, fontweight="bold", color="#d62728")

    logic_text = (
        "CONTAGION NETWORK LOGIC:\n"
        "• High-Pass Filter: Top 1.5% of absolute correlations only.\n"
        "• Red Edges: Critical transmission paths between systemic nodes.\n"
        "• Node Color: Intensity of local geometric torsion (Dp).\n"
        "• Backbone: The central cluster defines the 'Minsky Singularity' core."
    )
    footer_ax.text(0.0, 0.82, logic_text, ha="left", va="top", fontsize=14, linespacing=1.8)

    status_text = "SYSTEM STATUS: CONTAGION MAPPING ACTIVE"
    footer_ax.text(1.0, 0.88, status_text, ha="right", va="top",
                   fontsize=16, fontweight="bold", color="red",
                   bbox=dict(facecolor='white', edgecolor='red', alpha=0.1, pad=12))