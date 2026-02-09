import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import logging
from datetime import datetime
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

logger = logging.getLogger(__name__)

# ------------------------------------------------------------
#  Institutional Graphical Configuration
# ------------------------------------------------------------
CONTINENT_SHAPES = {
    "Americas": "s", "Europe": "o", "Asia": "^", "EMEA": "p",
    "Africa": "p", "LatAm": "h", "Unknown": "o"
}

SECTOR_PALETTE = {
    "Energy": "#e41a1c", "Materials": "#377eb8", "Industrials": "#4daf4a",
    "Consumer Discretionary": "#984ea3", "Consumer Staples": "#ff7f00",
    "Health Care": "#ffff33", "Financials": "#a65628", "Information Technology": "#f781bf",
    "Communication Services": "#999999", "Utilities": "#66c2a5", "Real Estate": "#fc8d62",
    "Commodities": "#8da0cb", "Rates": "#e78ac3", "Credit": "#a6d854",
    "FX": "#ffd92f", "Volatility": "#e5c494", "Carbon": "#b3b3b3",
    "Equity China": "#1b9e77", "Equity Eurozone": "#d95f02", "Equity Australia": "#7570b3",
    "Equity Brazil": "#e7298a", "Equity Japan": "#66a61e", "Equity Canada": "#e6ab02",
    "Equity India": "#a6761d", "Equity South Africa": "#666666", "Equity UK": "#1f78b4",
    "Equity Mexico": "#b2df8a", "Unknown": "#cccccc"
}

def radial_layout(G, stress_dict, seed=42):
    rng = np.random.default_rng(seed)
    nodes_sorted = sorted(G.nodes(), key=lambda n: stress_dict[n], reverse=True)
    stresses = np.array([stress_dict[n] for n in nodes_sorted])
    stresses_norm = (stresses - stresses.min()) / (stresses.max() - stresses.min() + 1e-9)

    pos = {}
    angles = np.linspace(0, 2 * np.pi, len(nodes_sorted), endpoint=False)
    for i, node in enumerate(nodes_sorted):
        s = stresses_norm[i]
        r = 0.15 if s >= 0.66 else (0.45 if s >= 0.33 else 0.80)
        theta = angles[i] + rng.normal(0, 0.03)
        jitter_r = r + rng.normal(0, 0.015)
        pos[node] = np.array([jitter_r * np.cos(theta), jitter_r * np.sin(theta)])
    return pos

def plot_risk_geometry_map(contagion_matrix, torsion_values, outflow_values, pc_profile, 
                           snapshot_date=None, max_links_per_pc=3, **kwargs):
    try:
        # 1. Logic for Top 15 Stressed PCs (Selection)
        stress_score = outflow_values - 0.5 * torsion_values
        top_idx = np.argsort(stress_score)[-15:]
        pc_sub = pc_profile.iloc[top_idx].reset_index(drop=True)
        C, outflow_sub = contagion_matrix[top_idx][:, top_idx], outflow_values[top_idx]
        pcs = pc_sub["PC"].tolist()

        G = nx.DiGraph()
        G.add_nodes_from(pcs)
        edges = []
        for i in range(len(pcs)):
            top_j = np.argsort(C[i])[-max_links_per_pc:]
            for j in top_j:
                if C[i][j] > 0: edges.append((pcs[i], pcs[j], C[i][j]))
        G.add_weighted_edges_from(edges)
        
        stress_dict = {pcs[i]: outflow_values[top_idx[i]] for i in range(len(pcs))}
        pos = radial_layout(G, stress_dict)

        # 2. Figure Geometry
        fig = plt.figure(figsize=(16, 22), facecolor='white')
        ax = fig.add_axes([0.05, 0.38, 0.90, 0.58])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("GLOBAL RISK GEOMETRY MAP\nTop 15 Stressed Principal Components (47 Series)", 
                     fontsize=26, fontweight="bold", pad=45)

        # Draw Quantized Rings
        for r, c in [(0.15, "#ff4d4d"), (0.45, "#ffb84d"), (0.80, "#4da6ff")]:
            ax.add_artist(plt.Circle((0, 0), r, color=c, fill=False, linewidth=3, alpha=0.7))
        
        ax.text(0, 0, "SYSTEMIC\nCORE", fontsize=10, ha="center", va="center", 
                color="black", fontweight="bold", alpha=0.8)

        # 3. Draw Flux and Nodes with Dynamic Sizing
        max_w = max([w for _, _, w in edges]) if edges else 1
        for u, v, w in edges:
            thickness = 4.5 * (w / max_w)
            dyn_arrowsize = 22 + (thickness * 2.5)
            nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=thickness, arrowstyle="-|>", 
                                   arrowsize=dyn_arrowsize, edge_color="#444444", alpha=0.5, 
                                   ax=ax, connectionstyle="arc3,rad=0.08", node_size=1500)

        for i, pc in enumerate(pcs):
            color = SECTOR_PALETTE.get(pc_sub.loc[i, "Sector_Dominant"], "#cccccc")
            shape = CONTINENT_SHAPES.get(pc_sub.loc[i, "Continent_Dominant"], "o")
            size = 1500 * (outflow_sub[i] / (outflow_sub.max() + 1e-6)) + 800
            ax.scatter(pos[pc][0], pos[pc][1], s=size, c=color, marker=shape, 
                       edgecolors="black", linewidths=1.2, zorder=3)
            ax.text(pos[pc][0], pos[pc][1], pc, fontsize=11, color="white", fontweight="bold", 
                    ha="center", va="center", zorder=4,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

        # 4. Final Footer (Source + Three Legend Columns)
        footer = fig.add_axes([0.05, 0.02, 0.90, 0.32])
        footer.axis("off")
        
        # Centered Source Line
        gen_date = snapshot_date or datetime.today().strftime("%Y-%m-%d")
        footer.text(0.5, 0.96, f"Source: Risk Geometry Analytics | System State: 47 Series | Generated: {gen_date}", 
                    ha="center", va="bottom", fontsize=14, color="black", fontweight="bold")
        footer.axhline(y=0.92, color="black", linewidth=1.5)

        # Legend Handles
        sorted_sec = sorted(SECTOR_PALETTE.keys())
        sec_h = [Line2D([0], [0], marker='o', color='white', markerfacecolor=SECTOR_PALETTE[s], 
                          markersize=8, label=s, linestyle='') for s in sorted_sec]
        
        risk_h = [
            Line2D([0], [0], color="#ff4d4d", lw=4, label="Systemic Core (High Emission)"),
            Line2D([0], [0], color="#ffb84d", lw=4, label="Induced Factors (Transmission)"),
            Line2D([0], [0], color="#4da6ff", lw=4, label="Peripheral Factors (Low Stress)")
        ]
        
        cont_h = [Line2D([0], [0], marker=CONTINENT_SHAPES[c], color='black', 
                             markerfacecolor='white', markersize=8, label=c, linestyle='') for c in sorted(CONTINENT_SHAPES.keys())]

        # Positioning Legengs in 3 distinct blocks
        # 1. Sector Group A
        leg_a = footer.legend(handles=sec_h[:14], title="SECTORS (GROUP A)", loc="upper left", 
                              bbox_to_anchor=(0.0, 0.90), ncol=2, fontsize=7, frameon=False)
        footer.add_artist(leg_a)
        
        # 2. Sector Group B
        leg_b = footer.legend(handles=sec_h[14:], title="SECTORS (GROUP B)", loc="upper left", 
                              bbox_to_anchor=(0.32, 0.90), ncol=2, fontsize=7, frameon=False)
        footer.add_artist(leg_b)

        # 3. Risk Hierarchy & Geography Combined in the last column
        footer.legend(handles=risk_h + cont_h, title="RISK HIERARCHY & GEOGRAPHY", loc="upper left", 
                      bbox_to_anchor=(0.66, 0.90), fontsize=8, frameon=False)

        return fig, ax
    except Exception as e:
        logger.error(f"Error in plot_risk_geometry_map: {e}", exc_info=True)
        return None, None