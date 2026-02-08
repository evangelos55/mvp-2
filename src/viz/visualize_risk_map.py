import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


# ------------------------------------------------------------
#  Shape mapping for continents
# ------------------------------------------------------------

CONTINENT_SHAPES = {
    "Americas": "s",      # square
    "Europe": "o",        # circle
    "Asia": "^",          # triangle
    "EMEA": "p",          # pentagon
    "Africa": "p",        # pentagon
    "LatAm": "h",         # hexagon
    "Unknown": "o"
}


# ------------------------------------------------------------
#  Main function: Risk Geometry Map
# ------------------------------------------------------------

def plot_risk_geometry_map(
    contagion_matrix: np.ndarray,
    torsion_values: np.ndarray,
    outflow_values: np.ndarray,
    pc_profile: pd.DataFrame,
    sector_map: dict,
    continent_map: dict,
    snapshot_date: str = None,
    max_links: int = 25
):
    """
    Build a hybrid risk geometry map:
    - Node shape = continent
    - Node cluster = sector
    - Node color = torsion
    - Node size = outflow
    - Edges = aggregated sector-to-sector contagion flows

    Parameters
    ----------
    contagion_matrix : np.ndarray
        PC-to-PC contagion matrix.
    torsion_values : np.ndarray
        Torsion values for each PC.
    outflow_values : np.ndarray
        Total contagion outflow for each PC.
    pc_profile : pd.DataFrame
        Table with columns ["PC", "Sector", "Continent"].
    sector_map : dict
        Asset → sector mapping (used indirectly).
    continent_map : dict
        Asset → continent mapping (used indirectly).
    snapshot_date : str
        Optional snapshot date for annotation.
    max_links : int
        Maximum number of sector-to-sector edges to display.

    Returns
    -------
    fig, ax : matplotlib figure and axis
    """

    try:
        logger.info("Building Risk Geometry Map...")

        # ------------------------------------------------------------
        # Validate inputs
        # ------------------------------------------------------------
        if contagion_matrix is None or pc_profile is None:
            logger.error("Missing required inputs for risk map.")
            return None, None

        N = contagion_matrix.shape[0]
        if len(pc_profile) != N:
            logger.error("PC profile length does not match contagion matrix.")
            return None, None

        # ------------------------------------------------------------
        # Build sector-to-sector aggregated flows
        # ------------------------------------------------------------
        logger.info("Aggregating sector-to-sector flows...")

        df = pd.DataFrame({
            "PC": pc_profile["PC"],
            "Sector": pc_profile["Sector"],
            "Continent": pc_profile["Continent"],
            "Torsion": torsion_values,
            "Outflow": outflow_values
        })

        # Build mapping PC index → sector
        pc_to_sector = df["Sector"].values

        # Aggregate flows by sector
        sector_flows = {}

        for i in range(N):
            for j in range(N):
                w = contagion_matrix[i, j]
                if w <= 0:
                    continue

                s_i = pc_to_sector[i]
                s_j = pc_to_sector[j]

                key = (s_i, s_j)
                sector_flows[key] = sector_flows.get(key, 0) + w

        # Convert to DataFrame
        df_flows = pd.DataFrame([
            {"From": k[0], "To": k[1], "Weight": v}
            for k, v in sector_flows.items()
        ])

        # Keep only strongest flows
        df_flows = df_flows.sort_values("Weight", ascending=False).head(max_links)

        # ------------------------------------------------------------
        # Build graph
        # ------------------------------------------------------------
        logger.info("Constructing graph...")

        G = nx.DiGraph()

        # Add nodes (sectors)
        sectors = sorted(df["Sector"].unique())
        for sec in sectors:
            G.add_node(sec)

        # Add edges (sector flows)
        for _, row in df_flows.iterrows():
            G.add_edge(row["From"], row["To"], weight=row["Weight"])

        # ------------------------------------------------------------
        # Layout: cluster by sector
        # ------------------------------------------------------------
        pos = nx.spring_layout(G, k=1.8, iterations=200)

        # ------------------------------------------------------------
        # Build figure
        # ------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(18, 14))
        ax.set_title("Global Risk Geometry Map", fontsize=22, fontweight="bold")

        # ------------------------------------------------------------
        # Draw nodes with continent shapes
        # ------------------------------------------------------------
        logger.info("Drawing nodes...")

        for sec in sectors:
            # PCs belonging to this sector
            pcs = df[df["Sector"] == sec]

            # Average torsion and outflow for the sector
            torsion_avg = pcs["Torsion"].mean()
            outflow_sum = pcs["Outflow"].sum()

            # Determine continent shape (most common)
            cont = pcs["Continent"].mode().iloc[0]
            shape = CONTINENT_SHAPES.get(cont, "o")

            # Node size
            size = 1200 * (outflow_sum / (df["Outflow"].max() + 1e-6))
            size = np.clip(size, 400, 3000)

            # Node color
            cmap = plt.get_cmap("seismic")
            color = cmap((torsion_avg - df["Torsion"].min()) /
                         (df["Torsion"].max() - df["Torsion"].min() + 1e-6))

            nx.scatter(
                [pos[sec][0]], [pos[sec][1]],
                s=size,
                c=[color],
                marker=shape,
                edgecolors="black",
                linewidths=1.2,
                ax=ax
            )

            ax.text(
                pos[sec][0], pos[sec][1],
                sec,
                fontsize=12,
                ha="center",
                va="center",
                color="white",
                fontweight="bold"
            )

        # ------------------------------------------------------------
        # Draw edges
        # ------------------------------------------------------------
        logger.info("Drawing edges...")

        max_w = df_flows["Weight"].max()

        for _, row in df_flows.iterrows():
            u, v, w = row["From"], row["To"], row["Weight"]

            width = 6 * (w / max_w)
            width = np.clip(width, 0.8, 10)

            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                width=width,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=18,
                edge_color="gray",
                alpha=0.6,
                ax=ax
            )

        # ------------------------------------------------------------
        # Add interpretation block
        # ------------------------------------------------------------
        ax.text(
            0.50, -0.12,
            "Interpretation:\n"
            "• Node shape = continent\n"
            "• Node cluster = sector\n"
            "• Node color = torsion (geometric stress)\n"
            "• Node size = outflow (stress emission)\n"
            "• Arrows = aggregated sector-to-sector contagion",
            transform=ax.transAxes,
            fontsize=12,
            ha="center",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray")
        )

        # ------------------------------------------------------------
        # Add date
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
        logger.info("Risk Geometry Map generated successfully.")
        return fig, ax

    except Exception as e:
        logger.error(f"Error in plot_risk_geometry_map: {e}", exc_info=True)
        return None, None
