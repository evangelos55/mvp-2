import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import os
from datetime import datetime
from signal_analysis import detect_anomalies

import networkx as nx

# --- Logger Setup ---
logger = logging.getLogger(__name__)

def plot_systemic_stress_report(csv_path, save_path="data/processed/systemic_stress_report.png"):
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    import matplotlib.dates as mdates
    from signal_analysis import detect_anomalies

    # --- Load data ---
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)

    # --- Keep only last 24 months ---
    last_24m = df.index.max() - pd.DateOffset(months=24)
    df = df[df.index >= last_24m]

    velocity = df["Manifold_Velocity"]
    fci = df["FCI"]

    # --- Detect anomalies ---
    vel_pos, vel_neg = detect_anomalies(velocity)
    fci_pos, fci_neg = detect_anomalies(fci)

    # --- Figure ---
    fig, ax1 = plt.subplots(figsize=(14, 6))
    # IMPORTANT : créer l’axe secondaire ici
    ax2 = ax1.twinx()


    # ==========================
    # 0. Background Stress Zones (like Entropy)
    # =========================
    #    
    #
    ax2.axhspan(0.00, 0.40, color="#d0f0c0", alpha=0.35, label="Normal (FCI < 0.40)")
    ax2.axhspan(0.40, 0.65, color="#fff4b2", alpha=0.35, label="Early Warning (0.40–0.65)")
    ax2.axhspan(0.65, 0.80, color="#ffd59e", alpha=0.35, label="High Stress (0.65–0.80)")
    ax2.axhspan(0.80, 1.00, color="#ffb3a7", alpha=0.35, label="Flash Condition (> 0.80)")
            
    ax2.set_ylim (0,1)

    # ==========================
    # 1. VELOCITY (Left Axis)
    # ==========================
    ax1.plot(
        velocity.index, velocity.values,
        color="#1f77b4", linewidth=1.4, label="Velocity (Rao)"
    )

    # anomalies
    ax1.scatter(velocity.index[vel_pos], velocity[vel_pos], color="green", s=28)
    ax1.scatter(velocity.index[vel_neg], velocity[vel_neg], color="red", s=28)

    # max/min
    vmax = velocity.idxmax()
    vmin = velocity.idxmin()

    ax1.scatter(vmax, velocity.max(), color="#1f77b4", s=45)
    ax1.text(vmax, velocity.max(), f" Maximum: {velocity.max():.3f}",
            fontsize=9, color="#1f77b4", ha="left", va="bottom")

    ax1.scatter(vmin, velocity.min(), color="#1f77b4", s=45)
    ax1.text(vmin, velocity.min(), f" Minimum: {velocity.min():.3f}",
            fontsize=9, color="#1f77b4", ha="left", va="top")


    # ==========================
    # 2. FCI (Right Axis)
    # ==========================
    ax2.plot(
        fci.index, fci.values,
        color="#d62728", linewidth=1.6, label="FCI(t)"
    )

    # anomalies
    ax2.scatter(fci.index[fci_pos], fci[fci_pos], color="green", s=28)
    ax2.scatter(fci.index[fci_neg], fci[fci_neg], color="red", s=28)

    # max/min
    fmax = fci.idxmax()
    fmin = fci.idxmin()

    ax2.scatter(fmax, fci.max(), color="#d62728", s=45)
    ax2.text(fmax, fci.max(), f" Maximum: {fci.max():.3f}",
            fontsize=9, color="#d62728", ha="left", va="bottom")

    ax2.scatter(fmin, fci.min(), color="#d62728", s=45)
    ax2.text(fmin, fci.min(), f" Minimum: {fci.min():.3f}",
            fontsize=9, color="#d62728", ha="left", va="top")


    # ==========================
    # 3. Date formatting (same as Entropy)
    # ==========================
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45, ha='right')


    # ==========================
    # 4. Layout & Legend
    # ==========================
    plt.title("Macro Stress Dashboard — Velocity & Flash Condition Index",
              fontsize=16, fontweight="bold")

    ax1.grid(alpha=0.30)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    plt.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_ricci_tomography(ricci_matrix, timestamp=None):
    """
    Generates a 17x17 Ricci Curvature Heatmap (In-house diagnostic tool).
    Includes the Factor Definition legend for the Analyst and Agentic layer.
    """
    logger.info("🔍 Generating Ricci Sectoral Tomography...")
    try:
        plt.figure(figsize=(14, 11))
        
        # Annot=True shows values for in-house precision [cite: 580]
        ax = sns.heatmap(ricci_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                         cbar_kws={'label': 'Ricci Curvature (Fragility)'})
        # Replace numeric ticks with PC labels
        pc_labels = [f"PC{i+1}" for i in range(ricci_matrix.shape[0])]
        ax.set_xticks(np.arange(len(pc_labels)) + 0.5)
        ax.set_yticks(np.arange(len(pc_labels)) + 0.5)
        ax.set_xticklabels(pc_labels, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(pc_labels, rotation=0, fontsize=9)

        
        # Reinforce diagonal (self-curvature)
        for i in range(ricci_matrix.shape[0]):
            ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor='black', linewidth=1.2))

        
        plt.title("Ricci Curvature Tomography: Internal Factor Fragility (PC1-PC17)", fontsize=14)
        
        # In-house factor definition legend [cite: 181, 191]
        legend_text = (
            "Interpretation of Ricci Curvature:\n"
            " • Negative curvature (blue): High fragility, contraction of geometric structure.\n"
            " • Near-zero curvature (white): Neutral regime, balanced factor interactions.\n"
            " • Positive curvature (red): Resilient structure, low systemic tension.\n\n"
             "Factor Interpretation:\n"
             " • PC1: Global Market Beta\n"
             " • PC2: Yield Curve & Style Rotation\n"
             " • PC3: Sectoral / Cyclical Rotation\n"
             " • PC4: Thematic & Idiosyncratic Flows\n"
             " • PC5: Residual & Tail Risk\n"
             " • PC6–PC17: Micro-Sectoral Frictions"
        )
        plt.figtext(0.05, -0.09, legend_text, ha="left", fontsize=9, 
                    bbox={"facecolor":"whitesmoke", "alpha":0.85, "pad":5})
        
        out_name = f"ricci_tomography_{timestamp}.png" if timestamp else "latest_ricci_tomography.png"
        path = os.path.join("data/processed", out_name)
        plt.savefig(path, dpi=300, bbox_inches='tight')
        
        logger.info(f" ✅ Ricci Tomography saved to {path}")
        plt.close()
        
    except Exception as e:
        logger.error(f" ❌ Ricci Heatmap visualization error: {e}")
        
def plot_entropy_report(entropy_series, save_path="entropy_report.png"):
    import matplotlib.pyplot as plt
    import numpy as np
    import matplotlib.dates as mdates
    from signal_analysis import detect_anomalies

    plt.figure(figsize=(14, 6))

    # Diversification zones (English)
    plt.axhspan(0.0, 0.45, color="#ffcccc", alpha=0.35, label="Low Diversification")
    plt.axhspan(0.45, 0.65, color="#fff2cc", alpha=0.35, label="Medium Diversification")
    plt.axhspan(0.65, 1.0, color="#d9ead3", alpha=0.35, label="High Diversification")

    # Entropy curve (finer line)
    plt.plot(
        entropy_series.index,
        entropy_series.values,
        color="purple",
        linewidth=1.4,          # finer, more institutional
        label="Entropy(t)"
    )

    # Min / Max markers
    min_val = entropy_series.min()
    max_val = entropy_series.max()
    min_date = entropy_series.idxmin()
    max_date = entropy_series.idxmax()

    plt.scatter([min_date], [min_val], color="red", s=50)
    plt.scatter([max_date], [max_val], color="green", s=50)

    plt.text(min_date, min_val, f"Minimum: {min_val:.3f}", color="red",
             fontsize=10, ha="right", va="bottom")
    plt.text(max_date, max_val, f"Maximum: {max_val:.3f}", color="green",
             fontsize=10, ha="left", va="bottom")

    # Anomaly detection (21-day ±3σ)
    pos_anom, neg_anom = detect_anomalies(entropy_series)

    # Plot anomalies (smaller points)
    plt.scatter(
        entropy_series.index[pos_anom],
        entropy_series[pos_anom],
        color="green",
        s=20,
        label="Positive Anomaly (+3σ)"
    )

    plt.scatter(
        entropy_series.index[neg_anom],
        entropy_series[neg_anom],
        color="red",
        s=20,
        label="Negative Anomaly (−3σ)"
    )

    # Monthly ticks on X-axis
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.MonthLocator())               # one tick per month
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))     # format YYYY-MM
    plt.xticks(rotation=45, ha='right')

    # Formatting
    plt.title("Spectral Entropy — Effective Diversification Regimes",
              fontsize=16, fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Entropy (0–1)")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_geometric_contagion_graph(distances, torsion, contagion_matrix, threshold=0.2):
    """
    Plot a Ricci-based geometric contagion graph with PC0 at the center.
    
    Parameters
    ----------
    distances : np.ndarray
        Array of shape (17,) representing geodesic distances (e.g., Dp) from PC0 to PC1–PC17.
    torsion : np.ndarray
        Array of shape (17,) representing local torsion per PCi.
    contagion_matrix : np.ndarray
        Array of shape (17, 17) representing directional contagion from PCi to PCj.
    threshold : float
        Minimum contagion value to draw an edge.
    """
    assert distances.shape == (17,)
    assert torsion.shape == (17,)
    assert contagion_matrix.shape == (17, 17)

    G = nx.DiGraph()
    labels = ['PC0'] + [f'PC{i+1}' for i in range(17)]

    # Position nodes: PC0 at center, others on circle scaled by distance
    angles = np.linspace(0, 2 * np.pi, 17, endpoint=False)
    pos = {'PC0': (0, 0)}
    for i, angle in enumerate(angles):
        r = distances[i]
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        pos[f'PC{i+1}'] = (x, y)

    # Add nodes
    for i in range(17):
        G.add_node(f'PC{i+1}', torsion=torsion[i])
    G.add_node('PC0', torsion=0)

    # Add edges for contagion > threshold
    for i in range(17):
        for j in range(17):
            if contagion_matrix[i, j] > threshold:
                G.add_edge(f'PC{i+1}', f'PC{j+1}', weight=contagion_matrix[i, j])

    # Plot
   
    node_colors = [G.nodes[n]['torsion'] for n in G.nodes ]
    fig,ax = plt.subplots(figsize=(10, 10))
    # Clean torsion values
    torsion_clean = np.nan_to_num(torsion, nan=0.0, posinf=0.0, neginf=0.0)

    # Ensure no negative or zero sizes
    torsion_clean = np.maximum(torsion_clean, 0.0)

    print("Nodes:", list(G.nodes))  
    print("Torsion length:", len(torsion_clean))

    # Build node sizes
    node_sizes = []
    for n in G.nodes:
        if n == "PC0":
            node_sizes.append(300)
        else:
            idx = int(n.replace("PC", "")) - 1  # shift index
            size = torsion_clean[idx] * 1000 + 50
            node_sizes.append(size)

    edges = G.edges(data=True)
    edge_colors = [d['weight'] for (_, _, d) in edges]
    edge_widths = [d['weight'] * 5 for (_, _, d) in edges]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, cmap=plt.cm.plasma, node_size=node_sizes, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=edge_colors,
                           edge_cmap=plt.cm.cool, width=edge_widths, arrows=True, ax=ax)

    sm_nodes = plt.cm.ScalarMappable(cmap=plt.cm.plasma, norm=plt.Normalize(vmin=min(torsion), vmax=max(torsion)))
    sm_edges = plt.cm.ScalarMappable(cmap=plt.cm.cool, norm=plt.Normalize(vmin=threshold, vmax=np.max(contagion_matrix)))

    cbar1 = fig.colorbar(sm_nodes, ax=ax, shrink=0.6, pad=0.02)
    cbar1.set_label("Torsion (Node Color/Size)")

    cbar2 = fig.colorbar(sm_edges, ax=ax, shrink=0.6, pad=0.08)
    cbar2.set_label("Contagion Intensity (Edge Color/Width)")

    plt.title("Ricci-Based Geometric Contagion Graph (PC0 Centered)", fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Autonomously test the macro report
    plot_systemic_stress_report()