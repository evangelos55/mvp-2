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
            r = 0.15      # systemic core
        elif s >= 0.33:
            r = 0.45      # amplifiers
        else:
            r = 0.80      # receivers / periphery
        radii.append(r)
    radii = np.array(radii)

    angles = np.linspace(0, 2 * np.pi, len(nodes_sorted), endpoint=False)

    pos = {}
    for i, node in enumerate(nodes_sorted):
        r = radii[i]
        theta = angles[i]

        jitter_r = r + rng.normal(0, 0.01)
        jitter_theta = theta + rng.normal(0, 0.02)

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

        fig, ax = plt.subplots(figsize=(20, 16))
        ax.set_title("Global Risk Geometry Map (Top 15 Stressed PCs)",
                     fontsize=24, fontweight="bold")

        for cr in [0.15, 0.45, 0.80]:
            circ = plt.Circle(
                (0, 0), cr,
                color="lightgray",
                fill=False,
                linestyle="--",
                linewidth=1.0,
                alpha=0.75
            )
            ax.add_artist(circ)

        ax.text(
            0, 0,
            "Systemic\nCore",
            fontsize=11,
            ha="center",
            va="center",
            color="dimgray",
            alpha=0.8
        )

        for i, pc in enumerate(pcs):
            sector = pc_sub.loc[i, "Sector_Dominant"]
            continent = pc_sub.loc[i, "Continent_Dominant"]

            color = SECTOR_PALETTE.get(sector, "#cccccc")
            shape = CONTINENT_SHAPES.get(continent, "o")

            size = 1400 * (outflow_sub[i] / (outflow_sub.max() + 1e-6)) + 700

            ax.scatter(
                pos[pc][0], pos[pc][1],
                s=size, c=color, marker=shape,
                edgecolors="black", linewidths=0.8, alpha=0.9
            )

            ax.text(
                pos[pc][0], pos[pc][1], pc,
                fontsize=12,
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2, foreground="black")]
            )

        max_w = max([w for _, _, w in edges]) if edges else 1
        for u, v, w in edges:
            width = 5 * (w / max_w)
            nx.draw_networkx_edges(
                G, pos, edgelist=[(u, v)],
                width=width, arrows=True,
                arrowstyle="-|>", arrowsize=26,
                edge_color="dimgray", alpha=0.70, ax=ax
            )

        sector_handles = [
            Line2D([0], [0], marker='o', color='white',
                   markerfacecolor=SECTOR_PALETTE[s], markersize=10, label=s)
            for s in sorted(SECTOR_PALETTE.keys())
        ]
        legend1 = ax.legend(
            handles=sector_handles,
            title="Sectors (node colors)",
            loc="center left",
            bbox_to_anchor=(-0.22, 0.75),
            fontsize=9,
            title_fontsize=10,
            frameon=True
        )
        ax.add_artist(legend1)

        continent_handles = [
            Line2D([0], [0], marker=CONTINENT_SHAPES[c], color='black',
                   markerfacecolor='white', markersize=10, label=c)
            for c in sorted(CONTINENT_SHAPES.keys())
        ]
        legend2 = ax.legend(
            handles=continent_handles,
            title="Continents (node shapes)",
            loc="center left",
            bbox_to_anchor=(-0.22, 0.45),
            fontsize=9,
            title_fontsize=10,
            frameon=True
        )
        ax.add_artist(legend2)

        arrow_handle = Line2D(
            [0], [0], color="dimgray", linewidth=3,
            marker=r"$\rightarrow$", markersize=16,
            label="Contagion direction (PC → PC)"
        )
        legend3 = ax.legend(
            handles=[arrow_handle],
            loc="center left",
            bbox_to_anchor=(-0.22, 0.25),
            fontsize=9,
            title_fontsize=10,
            frameon=True
        )
        ax.add_artist(legend3)

        ax.text(
            0.50, -0.12,
            "Interpretation:\n"
            "• Nodes = 15 most stressed PCs\n"
            "• Node color = dominant sector\n"
            "• Node shape = dominant continent\n"
            "• Node size = stress (outflow)\n"
            "• Radial rings = systemic core / amplifiers / receivers\n"
            "• Arrows = strongest contagion links (PC→PC)",
            transform=ax.transAxes,
            fontsize=12,
            ha="center",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray")
        )

        generation_date = datetime.today().strftime("%Y-%m-%d")
        ax.text(
            0.98, -0.12,
            f"Generated: {generation_date}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=11,
            color="gray"
        )

        ax.axis("off")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_risk_geometry_map: {e}", exc_info=True)
        return None, None
