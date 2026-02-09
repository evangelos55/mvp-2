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
#  Node shapes by continent
# ------------------------------------------------------------
CONTINENT_SHAPES = {
    "Americas": "s",
    "Europe": "o",
    "Asia": "^",
    "EMEA": "p",
    "Africa": "p",
    "LatAm": "h",
    "Unknown": "o"
}

# ------------------------------------------------------------
#  Sector color palette
# ------------------------------------------------------------
SECTOR_PALETTE = {
    "Energy": "#e41a1c",
    "Materials": "#377eb8",
    "Industrials": "#4daf4a",
    "Consumer Discretionary": "#984ea3",
    "Consumer Staples": "#ff7f00",
    "Health Care": "#ffff33",
    "Financials": "#a65628",
    "Information Technology": "#f781bf",
    "Communication Services": "#999999",
    "Utilities": "#66c2a5",
    "Real Estate": "#fc8d62",
    "Commodities": "#8da0cb",
    "Rates": "#e78ac3",
    "Credit": "#a6d854",
    "FX": "#ffd92f",
    "Volatility": "#e5c494",
    "Carbon": "#b3b3b3",
    "Equity China": "#1b9e77",
    "Equity Eurozone": "#d95f02",
    "Equity Australia": "#7570b3",
    "Equity Brazil": "#e7298a",
    "Equity Japan": "#66a61e",
    "Equity Canada": "#e6ab02",
    "Equity India": "#a6761d",
    "Equity South Africa": "#666666",
    "Equity UK": "#1f78b4",
    "Equity Mexico": "#b2df8a",
    "Unknown": "#cccccc"
}

# ------------------------------------------------------------
#  Radial layout (institutional, quantized)
# ------------------------------------------------------------
def radial_layout(G, stress_dict, seed=42):
    rng = np.random.default_rng(seed)
    nodes_sorted = sorted(G.nodes(), key=lambda n: stress_dict[n], reverse=True)

    stresses = np.array([stress_dict[n] for n in nodes_sorted])
    stresses_norm = (stresses - stresses.min()) / (stresses.max() - stresses.min() + 1e-9)

    radii = []
    for s in stresses_norm:
        if s >= 0.66:
            r = 0.15
        elif s >= 0.33:
            r = 0.45
        else:
            r = 0.80
        radii.append(r)
    radii = np.array(radii)

    angles = np.linspace(0, 2 * np.pi, len(nodes_sorted), endpoint=False)

    pos = {}
    for i, node in enumerate(nodes_sorted):
        r = radii[i]
        theta = angles[i]
        # Jitter pour éviter les superpositions parfaites
        jitter_r = r + rng.normal(0, 0.015)
        jitter_theta = theta + rng.normal(0, 0.03)
        x = jitter_r * np.cos(jitter_theta)
        y = jitter_r * np.sin(jitter_theta)
        pos[node] = np.array([x, y])

    return pos

# ------------------------------------------------------------
#  Main plotting function
# ------------------------------------------------------------
def plot_risk_geometry_map(
    contagion_matrix: np.ndarray,
    torsion_values: np.ndarray,
    outflow_values: np.ndarray,
    pc_profile: pd.DataFrame,
    sector_map: dict,
    continent_map: dict,
    snapshot_date: str = None,
    max_links_per_pc: int = 3
):
    try:
        logger.info("Building institutional Risk Geometry Map...")

        # Sélection des Top PCs (Stress Score)
        stress_score = outflow_values - 0.5 * torsion_values
        top_idx = np.argsort(stress_score)[-15:]

        pc_sub = pc_profile.iloc[top_idx].reset_index(drop=True)
        C = contagion_matrix[top_idx][:, top_idx]
        outflow_sub = outflow_values[top_idx]

        pcs = pc_sub["PC"].tolist()
        N = len(pcs)

        G = nx.DiGraph()
        for pc in pcs:
            G.add_node(pc)

        edges = []
        for i in range(N):
            row = C[i]
            top_j = np.argsort(row)[-max_links_per_pc:]
            for j in top_j:
                if row[j] > 0:
                    edges.append((pcs[i], pcs[j], row[j]))

        for u, v, w in edges:
            G.add_edge(u, v, weight=w)

        stress_dict = {pcs[i]: outflow_values[top_idx[i]] for i in range(N)}
        pos = radial_layout(G, stress_dict)

        # ------------------------------------------------------------
        #  Figure Setup (Ajustement du ratio pour inclusion footer)
        # ------------------------------------------------------------
        fig = plt.figure(figsize=(16, 20), facecolor='white')
        
        # Axe du graphe principal (Haut)
        ax = fig.add_axes([0.05, 0.32, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")

        ax.set_title("GLOBAL RISK GEOMETRY MAP\nTop 15 Stressed Principal Components",
                     fontsize=24, fontweight="bold", pad=30, fontfamily='sans-serif')

        # ------------------------------------------------------------
        #  EconoSysmographe rings
        # ------------------------------------------------------------
        rings = [(0.15, "#ff4d4d"), (0.45, "#ffb84d"), (0.80, "#4da6ff")]
        for radius, color in rings:
            circ = plt.Circle((0, 0), radius, color=color, fill=False, 
                              linestyle="-", linewidth=3, alpha=0.8)
            ax.add_artist(circ)

        ax.text(0, 0, "SYSTEMIC\nCORE", fontsize=10, ha="center", va="center", 
                color="dimgray", fontweight="bold", alpha=0.6)

        # ------------------------------------------------------------
        #  Draw nodes
        # ------------------------------------------------------------
        for i, pc in enumerate(pcs):
            sector = pc_sub.loc[i, "Sector_Dominant"]
            continent = pc_sub.loc[i, "Continent_Dominant"]
            color = SECTOR_PALETTE.get(sector, "#cccccc")
            shape = CONTINENT_SHAPES.get(continent, "o")
            size = 1400 * (outflow_sub[i] / (outflow_sub.max() + 1e-6)) + 800

            ax.scatter(pos[pc][0], pos[pc][1], s=size, c=color, marker=shape,
                       edgecolors="black", linewidths=1.2, alpha=0.95, zorder=3)

            ax.text(pos[pc][0], pos[pc][1], pc, fontsize=11, ha="center", va="center",
                    color="white", fontweight="bold", zorder=4,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="black")])

        # ------------------------------------------------------------
        #  Draw edges
        # ------------------------------------------------------------
        if edges:
            max_w = max([w for _, _, w in edges])
            for u, v, w in edges:
                width = 4.5 * (w / max_w)
                nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=width, 
                                       arrows=True, arrowstyle="-|>", arrowsize=22,
                                       edge_color="#444444", alpha=0.6, ax=ax, 
                                       connectionstyle="arc3,rad=0.1")

        # ------------------------------------------------------------
        #  Footer Panel (Institutional Style)
        # ------------------------------------------------------------
        footer = fig.add_axes([0.05, 0.05, 0.90, 0.22])
        footer.axis("off")
        footer.axhline(y=0.98, color="black", linewidth=1.5)

        # Préparation des handles
        sorted_sectors = sorted(SECTOR_PALETTE.keys())
        sector_handles = [Line2D([0], [0], marker='o', color='white', markerfacecolor=SECTOR_PALETTE[s], 
                          markersize=10, label=s) for s in sorted_sectors]

        continent_handles = [Line2D([0], [0], marker=CONTINENT_SHAPES[c], color='black', 
                             markerfacecolor='white', markersize=10, label=c) 
                             for c in sorted(CONTINENT_SHAPES.keys())]

        arrow_handle = Line2D([0], [0], color="#444444", linewidth=2, marker=r"$\rightarrow$", 
                              markersize=12, label="Contagion Flow")

        # Légendes en colonnes (Layout institutionnel)
        leg1 = footer.legend(handles=sector_handles[:14], title="SECTORS (GROUP A)",
                             loc="upper left", bbox_to_anchor=(0.0, 0.95),
                             ncol=2, fontsize=8, title_fontsize=9, frameon=False)
        footer.add_artist(leg1)

        leg2 = footer.legend(handles=sector_handles[14:], title="SECTORS (GROUP B)",
                             loc="upper left", bbox_to_anchor=(0.35, 0.95),
                             ncol=2, fontsize=8, title_fontsize=9, frameon=False)
        footer.add_artist(leg2)

        leg3 = footer.legend(handles=continent_handles + [arrow_handle], title="SYSTEM GEOGRAPHY",
                             loc="upper left", bbox_to_anchor=(0.75, 0.95),
                             ncol=1, fontsize=8, title_fontsize=9, frameon=False)

        # Infos de bas de page
        gen_date = snapshot_date or datetime.today().strftime("%Y-%m-%d")
        footer.text(1.0, 0.05, f"Source: Risk Geometry Analytics | Generated: {gen_date}", 
                    ha="right", va="bottom", fontsize=10, color="gray", fontweight="bold")

        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_risk_geometry_map: {e}", exc_info=True)
        return None, None