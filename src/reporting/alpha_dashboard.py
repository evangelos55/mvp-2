import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def generate_alpha_dashboard(ricci_matrix, pc_meta, save_path, snapshot_date):
    """
    Alpha Geometry Dashboard – Structural Risk & Resilience for Asset Management.
    """
    try:
        plt.style.use("seaborn-v0_8-darkgrid")
        fig = plt.figure(figsize=(16, 11))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.3)

        # DATA PREPARATION
        ricci_diag = np.diag(ricci_matrix)
        df_ricci = pd.DataFrame({
            "PC": np.arange(1, len(ricci_diag) + 1),
            "Ricci": ricci_diag
        })
        df_merged = df_ricci.merge(pc_meta[["PC", "Asset", "Country", "Sector"]], on="PC", how="left")

        # --------------------------------------------------------
        # 1) CROSS-COUNTRY RISK MAP (Ricci Connectivity)
        # --------------------------------------------------------
        ax1 = fig.add_subplot(gs[0, 0])
        df_geo_matrix = pd.DataFrame(ricci_matrix, 
                                     index=pc_meta['Country'][:len(ricci_matrix)], 
                                     columns=pc_meta['Country'][:len(ricci_matrix)])
        geo_pivot = df_geo_matrix.groupby(level=0).mean().T.groupby(level=0).mean()
        
        sns.heatmap(geo_pivot, cmap="RdYlGn", center=0.0, annot=True, fmt=".2f", ax=ax1)
        ax1.set_title("CROSS-COUNTRY RISK MAP (Geometric Stability)", fontsize=12, fontweight='bold')

        # --------------------------------------------------------
        # 2) SYSTEMIC HEALTH (Ricci Curvature Distribution)
        # --------------------------------------------------------
        ax2 = fig.add_subplot(gs[0, 1])
        sns.kdeplot(df_merged['Ricci'], fill=True, color="steelblue", ax=ax2)
        ax2.axvline(0, color='red', linestyle='--', label="Fragility Threshold")
        ax2.set_title("SYSTEMIC HEALTH (Curvature Distribution)", fontsize=12)
        ax2.set_xlabel("Ricci Index")
        ax2.legend()
        
        # --------------------------------------------------------
        # 3) GEOMETRIC RESILIENCE BY MARKET
        # --------------------------------------------------------
        ax3 = fig.add_subplot(gs[1, 0])
        target_countries = ['Germany', 'France', 'Spain', 'Portugal', 'United Kingdom', 'Global']
        df_target = df_merged[df_merged['Country'].isin(target_countries)]
        
        country_resilience = df_target.groupby("Country")["Ricci"].mean().sort_values()
        colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in country_resilience]
        
        country_resilience.plot(kind="barh", ax=ax3, color=colors)
        ax3.set_title("GEOMETRIC RESILIENCE BY MARKET (Higher = Safer)", fontsize=12, fontweight='bold')
        ax3.set_xlabel("Ricci Stability Index")

        # --------------------------------------------------------
        # 4) ALPHA SIGNALS: STRATEGIC ALLOCATION
        # --------------------------------------------------------
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis("off")
        
        df_alpha = df_merged.sort_values("Ricci")
        
        ax4.text(0.0, 0.95, "STRATEGIC ALLOCATION SIGNALS", fontsize=13, fontweight="bold", color="#2c3e50")
        
        # RISK ZONE
        ax4.text(0.0, 0.82, "🚨 CRITICAL ALERTS (Exit / Hedge)", fontweight="bold", color="#c0392b")
        stress = df_alpha.head(3)
        for i, (_, row) in enumerate(stress.iterrows()):
            ax4.text(0.05, 0.74 - (i*0.07), f"• {row['Asset']} ({row['Country']}): Structural Fragility Identified", fontsize=11)

        # OPPORTUNITY ZONE
        ax4.text(0.0, 0.50, "💎 ALPHA OPPORTUNITIES (Buy / Overweight)", fontweight="bold", color="#27ae60")
        stable = df_alpha.tail(3)
        for i, (_, row) in enumerate(stable.iterrows()):
            ax4.text(0.05, 0.42 - (i*0.07), f"• {row['Asset']} ({row['Country']}): Robust Market Structure", fontsize=11)
            
        ax4.text(0.0, 0.15, f"Source: AlphaGeometricEngine | Snapshot: {snapshot_date}", fontsize=9, style='italic')

        plt.tight_layout()
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        return True

    except Exception as e:
        print(f"[ERROR] Alpha dashboard failed: {e}")
        return False