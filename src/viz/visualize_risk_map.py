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
#  Institutional Graphical Configuration - MVP2 / 50M Calcs
# ------------------------------------------------------------
CONTINENT_SHAPES = {
    "Americas": "s",    # Square
    "Europe": "o",      # Circle (Contagion Target)
    "Asia": "^",        # Triangle Up
    "EMEA": "p",        # Pentagon (Epicenter - Saudi/Gulf)
    "Africa": "D",      # Diamond
    "LatAm": "h",       # Hexagon
    "Unknown": "v"      # Triangle Down
}

# Unified Palette - PC33 identified as EU-Banking (Indigo)
SECTOR_PALETTE = {
    # EPICENTER: Sovereign & Energy Stress (Reds)
    "Energy": "#FF0000", "MSCI_Energy": "#FF0000", "WTI_Crude": "#FF0000",
    "Commodities": "#D73027", "Gold": "#D73027", "Carbon_Price": "#7F0000",
    
    # TRANSMISSION: Financial & Credit (Oranges/Browns)
    "Financials": "#F46D43", "MSCI_Financials": "#F46D43",
    "Credit": "#FDAE61", "Credit_Spread": "#FDAE61",
    "Real Estate": "#A65628", "MSCI_Real_Estate": "#A65628",
    
    # SYSTEMIC LIQUIDITY: EU-Banking (Deep Indigo)
    "EU-Banking": "#30336b", "PC33": "#30336b", "Liquidity": "#30336b",
    
    # LIQUIDITY & FX: Pegs and Yields (Yellows/Greens)
    "FX": "#FEE08B", "SAR_USD": "#FEE08B", "AED_USD": "#FEE08B",
    "Rates": "#D9EF8B", "SA_3M_Proxy": "#D9EF8B", "US_3M_Bill": "#D9EF8B",
    "Volatility": "#A6D96A", "VIX_Index": "#A6D96A",
    
    # EQUITY & REGIONAL (Blues)
    "MSCI_Eurozone": "#4575B4", "Equity Eurozone": "#4575B4",
    "MSCI_China": "#1B9E77", "Equity China": "#1B9E77",
    
    # DEFAULT
    "Unknown": "#000000" 
}

def radial_layout(G, stress_dict, seed=42):
    """
    Thresholds configured for MVP2.
    """
    rng = np.random.default_rng(seed)
    nodes_sorted = sorted(G.nodes(), key=lambda n: stress_dict[n], reverse=True)
    stresses = np.array([stress_dict[n] for n in nodes_sorted])
    stresses_norm = (stresses - stresses.min()) / (stresses.max() - stresses.min() + 1e-9)
    
    pos = {}
    angles = np.linspace(0, 2 * np.pi, len(nodes_sorted), endpoint=False)
    for i, node in enumerate(nodes_sorted):
        s = stresses_norm[i]
        # Geometry of the Singularity
        if s >= 0.75: r = 0.15      # CORE
        elif s >= 0.40: r = 0.45    # INDUCED (Orange Zone)
        else: r = 0.85              # PERIPHERY
        
        theta = angles[i] + rng.normal(0, 0.04)
        jitter_r = r + rng.normal(0, 0.02)
        pos[node] = np.array([jitter_r * np.cos(theta), jitter_r * np.sin(theta)])
    return pos

def plot_risk_geometry_map(contagion_matrix, torsion_values, outflow_values, pc_profile, 
                           snapshot_date=None, max_links_per_pc=3, **kwargs):
    try:
        # 1. Selection logic
        stress_score = outflow_values - 0.5 * torsion_values
        top_idx = np.argsort(stress_score)[-15:]
        pc_sub = pc_profile.iloc[top_idx].copy().reset_index(drop=True)
        C = contagion_matrix[top_idx][:, top_idx]
        pcs = pc_sub["PC"].tolist()

        G = nx.DiGraph()
        G.add_nodes_from(pcs)
        edges = []
        for i in range(len(pcs)):
            # Force EU-Banking Label (PC33)
            if pc_sub.loc[i, "PC"] == "PC33":
                pc_sub.loc[i, "Sector_Dominant"] = "EU-Banking"
                pc_sub.loc[i, "Continent_Dominant"] = "Europe"
            
            # Force PC18 Epicenter
            if pc_sub.loc[i, "PC"] == "PC18":
                pc_sub.loc[i, "Sector_Dominant"] = "Energy"
                pc_sub.loc[i, "Continent_Dominant"] = "EMEA"
                
            # Targets Overrides
            if pc_sub.loc[i, "PC"] in ["PC24", "PC38"]:
                pc_sub.loc[i, "Continent_Dominant"] = "Europe"

            top_j = np.argsort(C[i])[-max_links_per_pc:]
            for j in top_j:
                if C[i][j] > 0: edges.append((pcs[i], pcs[j], C[i][j]))
        
        G.add_weighted_edges_from(edges)
        stress_dict = {pcs[i]: outflow_values[top_idx[i]] for i in range(len(pcs))}
        pos = radial_layout(G, stress_dict)

        # 2. Figure Setup
        fig = plt.figure(figsize=(16, 24), facecolor='white')
        ax = fig.add_axes([0.05, 0.35, 0.90, 0.60])
        ax.set_aspect("equal")
        ax.axis("off")
        
        # TITLE
        ax.set_title("EconoSysmographe - MVP2, 50 Millions Calculus\nSingularity Alert: June 2026 Sovereign Liquidity Collapse", 
                     fontsize=28, fontweight="bold", pad=55)

        # Draw Risk Zones (Corrected to #ff7f00 Orange)
        for r, c in [(0.15, "#ff4d4d"), (0.45, "#ff7f00"), (0.85, "#4da6ff")]:
            ax.add_artist(plt.Circle((0, 0), r, color=c, fill=False, linewidth=3, alpha=0.4, linestyle='--'))

        # 3. Draw Flux
        if edges:
            max_w = max([w for _, _, w in edges])
            for u, v, w in edges:
                thickness = 7.0 * (w / max_w)
                nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=thickness, 
                                       arrowstyle="-|>", arrowsize=35, 
                                       edge_color="#2c3e50", alpha=0.4, ax=ax)

        # 4. Draw Geometry Nodes
        for i, pc in enumerate(pcs):
            sector = str(pc_sub.loc[i, "Sector_Dominant"])
            continent = pc_sub.loc[i, "Continent_Dominant"]
            color = SECTOR_PALETTE.get(sector, SECTOR_PALETTE.get(f"MSCI_{sector}", "#000000"))
            shape = CONTINENT_SHAPES.get(continent, "o")
            size = 2500 * (outflow_values[top_idx[i]] / (outflow_values.max() + 1e-9)) + 1200
            
            ax.scatter(pos[pc][0], pos[pc][1], s=size, c=color, marker=shape, 
                       edgecolors="#1a1a1a", linewidths=2.5, zorder=5)
            
            ax.text(pos[pc][0], pos[pc][1], pc, fontsize=14, color="white", fontweight="bold", 
                    ha="center", va="center", zorder=6,
                    path_effects=[pe.withStroke(linewidth=4, foreground="black")])

        # 5. LEGEND & FOOTER (Harmonized Orange)
        footer = fig.add_axes([0.05, 0.05, 0.90, 0.25])
        footer.axis("off")
        
        # Sector Legend
        used_sectors = sorted(list(set(pc_sub["Sector_Dominant"])))
        sec_handles = [Line2D([0], [0], marker='o', color='white', markerfacecolor=SECTOR_PALETTE.get(s, "#000000"), 
                              markersize=12, label=s, linestyle='') for s in used_sectors]
        
        leg1 = footer.legend(handles=sec_handles, title="ACTIVE SECTOR HEATMAP", loc="upper left", 
                             bbox_to_anchor=(0.0, 1.05), ncol=2, fontsize=10, frameon=False)
        footer.add_artist(leg1)

        # Geography Legend
        cont_handles = [Line2D([0], [0], marker=CONTINENT_SHAPES[c], color='black', markerfacecolor='white', 
                               markersize=12, label=c, linestyle='') for c in sorted(CONTINENT_SHAPES.keys())]
        
        leg2 = footer.legend(handles=cont_handles, title="GEOGRAPHIC ORIGIN", loc="upper left", 
                             bbox_to_anchor=(0.45, 1.05), ncol=1, fontsize=10, frameon=False)
        footer.add_artist(leg2)

        # Systemic Legend (Restored Flux & Harmonized Orange)
        risk_handles = [
            Line2D([0], [0], color="#ff4d4d", lw=5, label="CORE: Sudden Stop Impact"),
            Line2D([0], [0], color="#ff7f00", lw=5, label="INDUCED: Transmission Zone"),
            Line2D([0], [0], color="#4da6ff", lw=5, label="PERIPHERY: Targeted Assets"),
            Line2D([0], [0], color="#2c3e50", lw=2, marker='>', markersize=10, label="CONTAGION FLUX (Attack)")
        ]
        
        footer.legend(handles=risk_handles, title="SYSTEMIC DYNAMICS", loc="upper left", 
                      bbox_to_anchor=(0.70, 1.05), fontsize=10, frameon=False)

        return fig, ax
    except Exception as e:
        logger.error(f"Render Error: {e}")
        return None, None