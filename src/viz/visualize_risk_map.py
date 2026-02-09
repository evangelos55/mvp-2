import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import logging
from datetime import datetime
from matplotlib.lines import Line2D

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
#  Simplified Risk Geometry Map (Top 15 stressed PCs)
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
    """
    Simplified Risk Geometry Map:
    - Select top 15 most stressed PCs
    - Nodes = PCs
    - Node color = dominant sector
    - Node shape = dominant continent
    - Node size = stress (outflow)
    - Edges = strongest contagion links (PC→PC)
    """

    try:
        logger.info("Building simplified Risk Geometry Map...")

        # ------------------------------------------------------------
        # Compute stress score and select top 15 PCs
        # ------------------------------------------------------------
        stress_score = (
            1.0 * outflow_values -
            0.5 * torsion_values
        )

        top_idx = np.argsort(stress_score)[-15:]
        pc_sub = pc_profile.iloc[top_idx].reset_index(drop=True)

        C = contagion_matrix[top_idx][:, top_idx]
        torsion_sub = torsion_values[top_idx]
        outflow_sub = outflow_values[top_idx]

        N = len(pc_sub)
        pcs = pc_sub["PC"].tolist()

        # ------------------------------------------------------------
        # Build directed graph
        # ------------------------------------------------------------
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

        # ------------------------------------------------------------
        # Layout (force-directed)
        # ------------------------------------------------------------
        pos = nx.spring_layout(G, seed=42, k=2.0, iterations=300)

        # ------------------------------------------------------------
        # Build figure
        # ------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(20, 16))
        ax.set_title("Global Risk Geometry Map (Top 15 Stressed PCs)",
                     fontsize=24, fontweight="bold")

        # ------------------------------------------------------------
        # Draw nodes
        # ------------------------------------------------------------
        logger.info("Drawing PC nodes...")

        for i, pc in enumerate(pcs):

            sector = pc_sub.loc[i, "Sector_Dominant"]
            continent = pc_sub.loc[i, "Continent_Dominant"]

            color = SECTOR_PALETTE.get(sector, "#cccccc")
            shape = CONTINENT_SHAPES.get(continent, "o")

            size = 1400 * (outflow_sub[i] / (outflow_sub.max() + 1e-6)) + 700

            ax.scatter(
                pos[pc][0],
                pos[pc][1],
                s=size,
                c=color,
                marker=shape,
                edgecolors="black",
                linewidths=0.8,
                alpha=0.9
            )

            ax.text(
                pos[pc][0],
                pos[pc][1],
                pc,
                fontsize=12,
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

        # ------------------------------------------------------------
        # Draw edges
        # ------------------------------------------------------------
        logger.info("Drawing contagion edges...")

        max_w = max([w for _, _, w in edges]) if edges else 1

        for u, v, w in edges:
            width = 8 * (w / max_w)
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                width=width,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=28,
                edge_color="dimgray",
                alpha=0.75,
                ax=ax
            )

        # ------------------------------------------------------------
        # Legends inside the plot
        # ------------------------------------------------------------
        # Sector legend (colors)
        sector_handles = [
            Line2D([0], [0], marker='o', color='white',
                   markerfacecolor=SECTOR_PALETTE[s], markersize=10,
                   label=s)
            for s in sorted(SECTOR_PALETTE.keys())
        ]

        legend1 = ax.legend(
            handles=sector_handles,
            title="Sectors (node colors)",
            loc="upper left",
            fontsize=9,
            title_fontsize=10,
            frameon=True
        )
        ax.add_artist(legend1)

        # Continent legend (shapes)
        continent_handles = [
            Line2D([0], [0], marker=CONTINENT_SHAPES[c], color='black',
                   markerfacecolor='white', markersize=10,
                   label=c)
            for c in sorted(CONTINENT_SHAPES.keys())
        ]

        legend2 = ax.legend(
            handles=continent_handles,
            title="Continents (node shapes)",
            loc="upper left",
            bbox_to_anchor=(0.0, 0.55),
            fontsize=9,
            title_fontsize=10,
            frameon=True
        )
        ax.add_artist(legend2)

        # Arrow direction legend
        arrow_handle = Line2D(
            [0], [0],
            color="dimgray",
            linewidth=3,
            marker=r"$\rightarrow$",
            markersize=16,
            label="Contagion direction (PC → PC)"
        )

        legend3 = ax.legend(
            handles=[arrow_handle],
            loc="upper left",
            bbox_to_anchor=(0.0, 0.35),
            fontsize=9,
            title_fontsize=10,
            frameon=True
        )
        ax.add_artist(legend3)

        # ------------------------------------------------------------
        # Interpretation block
        # ------------------------------------------------------------
        ax.text(
            0.50, -0.12,
            "Interpretation:\n"
            "• Nodes = 15 most stressed PCs\n"
            "• Node color = dominant sector\n"
            "• Node shape = dominant continent\n"
            "• Node size = stress (outflow)\n"
            "• Arrows = strongest contagion links (PC→PC)",
            transform=ax.transAxes,
            fontsize=12,
            ha="center",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray")
        )

        # ------------------------------------------------------------
        # Date
        # ------------------------------------------------------------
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
        logger.info("Simplified Risk Geometry Map generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_risk_geometry_map: {e}", exc_info=True)
        return None, None
