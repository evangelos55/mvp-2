import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import logging
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

# --- INTERNAL SECTOR COLOR MAP (GUI-LEVEL OVERRIDE) ---
sector_color_map = {
    "EQUITY": "#1f77b4",
    "PRIVATE_EQUITY": "#d62728",
    "ENERGY": "#ff7f0e",
    "FINANCIALS": "#2ca02c",
    "REAL_ESTATE": "#9467bd",
    "RATES": "#7f7f7f",
}


def plot_risk_geometry_map(pc_meta, labels, save_path, **kwargs):
    """
    Figure 2: Risk Geometry Map.
    Zero-Copy Architecture: Reads directly from the pc_meta pointer.
    Agnostic Dimension: Auto-detects PC range (e.g., PC1-PC93).
    """
    try:
        # 1. AGNOSTIC DIMENSION DETECTION
        # No more hardcoded PC60 limit. We scan the Vault data directly.
        available_pcs = pc_meta['PC'].tolist()
        max_pc_idx = len(available_pcs)
        logger.info(f"Agnostic Scan: {max_pc_idx} dimensions detected for Paper 3 Analysis.")

        # Data extraction (Zero-copy principle: we use the pointer pc_meta)
        df = pc_meta

        # Identify the stress column (Stability or Ricci)
        stability_col = next((c for c in df.columns if 'Stability' in c or 'Ricci' in c), 'Stability')
        top_n = kwargs.get('top_n', 15)

        # Ensure institutional date formatting
        snapshot_date = kwargs.get('snapshot_date', datetime.now().strftime("%Y-%m-%d"))

        # 2. ALPHA SELECTION & DIFFERENTIAL TOPOLOGY
        # Sorting by most negative Ricci (Maximum Stress) across ALL dimensions
        df[stability_col] = pd.to_numeric(df[stability_col], errors='coerce')
        plot_df = df.sort_values(stability_col, ascending=True).head(top_n).copy()

        # --- STEP 2: NORMALISATION DES SECTEURS ---
        if "Asset_Sector" in plot_df.columns:
            plot_df["Asset_Sector"] = (
                plot_df["Asset_Sector"]
                .astype(str)
                .str.strip()
                .str.upper()
                .str.replace(" ", "_")
            )
        else:
            plot_df["Asset_Sector"] = "UNKNOWN"

        # --- STEP 3: MAPPING INTERNE SECTEUR → COULEUR ---
        extended_colors = {
            "EQUITY": "#1f77b4",
            "PE": "#d62728",
            "PRIVATE_EQUITY": "#d62728",
            "ENERGY": "#ff7f0e",
            "FINANCIALS": "#2ca02c",
            "BANKING": "#2ca02c",
            "REAL_ESTATE": "#9467bd",
            "RATES": "#7f7f7f",
            "MACRO": "#8c564b"
        }
        # --- FORCE PC1 AT CENTER ---
        if "PC1" in plot_df["PC"].values:
            plot_df.loc[plot_df["PC"] == "PC1", "x"] = 0
            plot_df.loc[plot_df["PC"] == "PC1", "y"] = 0

    # Inject sector information (Asset_Sector) from pc_meta
        if "Asset_Sector" in pc_meta.columns:
            plot_df = plot_df.merge(
            pc_meta[["PC", "Asset_Sector"]],
            on="PC",
            how="left"
        )

        # Differential Relief Logic (Handle extreme Ricci scale -5e10)
        s_vals = plot_df[stability_col].values
        s_min, s_max = s_vals.min(), s_vals.max()
        s_range = (s_max - s_min) if s_max != s_min else 1.0

        # Mapping variance to radius: Stress -> Wall (r=0.95), Stability -> Center (r=0.25)
        # We use sqrt expansion to ensure visibility in the 93 PC manifold
        r_linear = 0.25 + 0.70 * (1.0 - (s_vals - s_min) / s_range)
        radii = np.sqrt(r_linear)

        theta = np.linspace(0, 2 * np.pi, len(plot_df), endpoint=False)
        #plot_df['x'], plot_df['y'] = radii * np.cos(theta), radii * np.sin(theta)

        # Compute default positions
        x = radii * np.cos(theta)
        y = radii * np.sin(theta)

        plot_df["x"] = x
        plot_df["y"] = y

        # Override PC1
        if "PC1" in plot_df["PC"].values:
            plot_df.loc[plot_df["PC"] == "PC1", ["x", "y"]] = 0


    # 4. GRAPHICAL RENDERING
        fig, ax = plt.subplots(figsize=(14, 18), facecolor='white') # Increased height for footer
        ax.set_aspect('equal')

        # Radial Stability Zones (Background)

        # --- Radial Zones from labels.json ---
        layout = labels["layouts"]["fig2_radial"]

        for layer in ["core", "induced", "periphery"]:
            r = layout[layer]["radius"]
            color = layout[layer].get("color", "gray")
            label = layout[layer]["label"]

            # Cercle institutionnel
            ax.add_artist(
                plt.Circle(
                    (0, 0),
                    r,
                    color=color,
                    fill=False,
                    ls="--",
                    lw=1.2,
                    alpha=0.35
                )
            )

            # Label du cercle
            ax.text(
                0,
                r,
                label,
                ha="center",
                va="bottom",
                fontsize=12,
                color="black",
                alpha=0.8
            )
        # 4. INSTITUTIONAL FOOTER ADJUSTMENTS
    if contagion_matrix is not None:
        abs_mat = np.abs(contagion_matrix)
        # On baisse le seuil à 75% pour s'assurer de voir les interconnexions
        threshold = np.percentile(abs_mat, 75)

        for i_id in plot_df['PC']:
            for j_id in plot_df['PC']:
                if i_id == j_id: continue
                try:
                    # Vérification robuste des index
                    idx_i = available_pcs.index(i_id)
                    idx_j = available_pcs.index(j_id)

                    weight = abs_mat[idx_i, idx_j]
                    if weight > threshold:
                        src, dst = coords[i_id], coords[j_id]
                        # La largeur de la flèche dépend de l'intensité de la contagion
                        alpha_val = min(0.6, (weight / abs_mat.max()))
                        ax.annotate("", xy=dst, xytext=src,
                                    arrowprops=dict(arrowstyle="->",
                                                    color="red" if weight > np.percentile(abs_mat, 95) else "gray",
                                                    alpha=alpha_val,
                                                    lw=1.0 + (weight * 2)))
                except (ValueError, KeyError):
                    continue

        # 5. Rendu des Nœuds avec logique de couleur "fuzzy"
        for _, row in plot_df.iterrows():
            sector_raw = str(row.get("Asset_Sector", "")).upper()

            # Recherche de la couleur par correspondance de mot-clé
            node_color = "gray" # Default
            for key, color in extended_colors.items():
                if key in sector_raw:
                    node_color = color
                    break

            # Si labels['sectors'] existe et a une correspondance exacte, il gagne
            node_color = labels['sectors'].get(row.get("Asset_Sector"), node_color)

            geo_marker = labels['continents'].get(row.get('Country'),
                                                  labels['continents'].get(row.get('Continent'), 'o'))

            ax.scatter(row['x'], row['y'], c=node_color, marker=geo_marker,
                       s=1100, edgecolors='black', linewidths=1.2, zorder=5)

            ax.text(row['x'], row['y'], str(row['PC']), color='white',
                    ha='center', va='center', weight='bold', fontsize=9, zorder=6)
        # 6. INSTITUTIONAL FOOTER ADJUSTMENTS
        # Lowering the legend block by 30px (y = -0.25) and shifting Geography right (x = 1.15)
        _add_institutional_legends(ax, labels, pc_meta)

        # Final Formatting
        plt.title(f"{labels['titles']['fig2']}\nRisk Snapshot: {snapshot_date}",
                  fontsize=22, weight='bold', pad=40)

        # Ensure circular frame is not clipped
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.40, 1.15)
        ax.axis('off')

        # --- Institutional Footer (Bottom Panel) ---
        footer = fig.add_axes([0.05, 0.02, 0.90, 0.12])
        footer.axis("off")

        # Horizontal separator
        footer.axhline(y=0.92, color="black", linewidth=1.2)

        # Source + Date
        footer.text(
            0.5, 0.96,
            f"{labels['footer']['source']} | {labels['footer']['generated_prefix']}: {snapshot_date}",
            ha="center", va="bottom",
            fontsize=11, fontweight="bold"
        )

        # Confidentiality
        footer.text(
            0.0, 0.80,
            labels["footer"]["confidentiality"],
            ha="left", va="top",
            fontsize=10
        )

        # Disclaimer
        footer.text(
            1.0, 0.80,
            labels["footer"]["disclaimer"],
            ha="right", va="top",
            fontsize=10
        )



        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"✅ FIG2 (Risk Map) generated for {max_pc_idx} dimensions: {save_path}")
        return True

    except Exception as e:
        logger.error(f"Error in Risk Map generation: {e}", exc_info=True)
        return False

def _add_institutional_legends(ax, labels, pc_meta):
    """Adds professional legend blocks with Paper 3 alignment."""
    # Sector Legend: Shifted down (y = -0.25)
    s_h = [Line2D([0], [0], marker='o', color='w', label=s, mfc=c, ms=10)
           for s, c in labels['sectors'].items() if s != "Unknown"]
    l1 = ax.legend(handles=s_h, title="SECTORIAL EXPOSURE", loc="lower left",
                   bbox_to_anchor=(-0.1, -0.18), ncol=3, fontsize=9, frameon=False)
    ax.add_artist(l1)

    # --- Dynamic Country Legend (only countries present in the dataset) ---
    present_countries = sorted(set(pc_meta["Country"].dropna().tolist()))

    geo_handles = []
    for country in present_countries:
        marker = labels["continents"].get(country, labels["continents"].get("Unknown", "o"))
        geo_handles.append(
            Line2D([0], [0], marker=marker, color='w', label=country,
                   mfc='gray', ms=10, mec='k')
        )

    ax.legend(
        handles=geo_handles,
        title="GEOGRAPHIC ORIGIN",
        loc="lower right",
        bbox_to_anchor=(1.15, -0.18),
        ncol=2,
        fontsize=9,
        frameon=False
    )
