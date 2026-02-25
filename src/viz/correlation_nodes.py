import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import logging
import matplotlib.patheffects as pe

logger = logging.getLogger("CorrelationNodes")

def plot_correlation_nodes(contagion_matrix, metrics_df, save_path):
    """
    Step 10: Systemic Network Graph with High-Pass Filtering.
    - Percentile Filter at 98.5% to isolate the Minsky backbone.
    - Fix: Manual path_effects application on labels.
    """
    try:
        # 1. Setup Network
        G = nx.Graph()
        abs_mat = np.abs(np.array(contagion_matrix))
        threshold = np.percentile(abs_mat, 98.5)

        pcs = metrics_df['PC'].tolist()
        for i in range(len(pcs)):
            G.add_node(pcs[i])
            for j in range(i + 1, len(pcs)):
                if abs_mat[i, j] > threshold:
                    G.add_edge(pcs[i], pcs[j], weight=abs_mat[i, j])

        # 2. Nettoyage topologique
        G.remove_nodes_from(list(nx.isolates(G)))

        # 3. Layout avec forte répulsion pour le centre
        plt.figure(figsize=(16, 16), facecolor='white')
        pos = nx.spring_layout(G, k=0.5, iterations=100, seed=42)

        # 4. Coloration par Torsion
        node_colors = [metrics_df[metrics_df['PC'] == n]['Dp'].iloc[0] for n in G.nodes()]

        # 5. Rendu Graphique
        nodes = nx.draw_networkx_nodes(G, pos, node_size=1200, node_color=node_colors,
                                       cmap='YlOrRd', edgecolors='black', linewidths=2)
        nx.draw_networkx_edges(G, pos, alpha=0.4, edge_color='red', width=2)

        # --- FIX: APPLICATION MANUELLE DES PATH EFFECTS ---
        # nx.draw_networkx_labels retourne un dictionnaire de textes matplotlib
        labels = {n: n for n in G.nodes()}
        text_items = nx.draw_networkx_labels(G, pos, labels=labels, font_size=10,
                                             font_weight='bold', font_color='black')

        # On applique l'effet de contour à chaque étiquette individuellement
        stroke = [pe.withStroke(linewidth=3, foreground="white")]
        for _, t in text_items.items():
            t.set_path_effects(stroke)

        # 6. Formatage final
        plt.title("Filtered Systemic Correlation Network (98.5% Threshold)\nIsolation of the Minsky Singularity Core",
                  fontsize=22, fontweight='bold', pad=20)

        plt.colorbar(nodes, shrink=0.5, label="Geometric Torsion ($D_p$)")
        plt.figtext(0.5, 0.02, "CONFIDENTIAL - Top 1.5% Connections Only",
                    ha="center", fontsize=12, color='red', fontweight='bold')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"✅ FIG10 Fixed: Label collision resolved for {len(G.nodes())} nodes.")
        return True

    except Exception as e:
        logger.error(f"💥 Step 10 Failure: {e}", exc_info=True)
        return False