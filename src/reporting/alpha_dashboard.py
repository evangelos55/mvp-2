import pandas as pd
import numpy as np
import logging

logger = logging.getLogger("AlphaDashboard")

class AlphaDashboard:
    """
    Step 11: Hybrid Decision Dashboard.
    Translates Geometric Torsion and Network Contagion into Alpha Signals.
    """
    def __init__(self, metrics_df, contagion_matrix, factors_df, snapshot_date):
        self.metrics = metrics_df.copy()
        self.matrix = np.abs(np.array(contagion_matrix))
        self.factors = factors_df.copy()
        self.snapshot_date = snapshot_date

    def generate_signals(self, output_csv):
        """Calculates signals and exports the execution CSV."""
        # 1. Contagion Degree (High-Pass filter at 98.5%)
        threshold = np.percentile(self.matrix, 98.5)
        adj_matrix = (self.matrix > threshold).astype(int)
        contagion_degree = adj_matrix.sum(axis=1)

        # Map degrees to Principal Components
        pcs = self.metrics['PC'].tolist()
        degree_map = dict(zip(pcs, contagion_degree))
        self.metrics['Contagion_Links'] = self.metrics['PC'].map(degree_map)

        # 2. Systemic Regime Detection (Fig 4 Logic)
        pca_cols = [c for c in self.factors.columns if 'PC' in c]
        stress_series = np.sqrt((self.factors[pca_cols]**2).sum(axis=1))
        stress_smooth = stress_series.rolling(window=10).mean()

        current_stress = stress_smooth.iloc[-1]
        limit = stress_smooth.mean() + 2 * stress_smooth.std()
        regime = "SINGULARITY" if current_stress > limit else "NORMAL"

        # 3. Alpha Signal Mapping (Emoji-based for Markdown)
        def compute_signal(row):
            tr = row['Tr']  # Changement de Dp à tr
            links = row['Contagion_Links']

            # Minsky Singularity Rule basée sur la Torsion de Ricci
            if tr > 0.80 and links >= 2: return "🔴🔴🔴 STRONG SHORT"
            # Contagion Rule
            if tr > 0.60 or links >= 1: return "🔴🔴 SELL / HEDGE"
            # High Torsion Rule
            if tr > 0.40: return "🟠 MONITOR"
            # Safe Haven Rule (Torsion faible et pas de liens de contagion)
            if tr < 0.15 and links == 0: return "🟢 LONG"
            return "🟡 NEUTRAL"
        self.metrics['Signal'] = self.metrics.apply(compute_signal, axis=1)

        # 4. Export CSV for execution
        # FIX: Replaced 'Sector' with 'Business_Group' as per logs
        self.metrics[['PC', 'Business_Group', 'Tr', 'Contagion_Links', 'Signal']].to_csv(output_csv, index=False)
        return regime, current_stress, limit

    def get_markdown_report(self, regime, current_stress, limit):
        """Generates the final institutional Markdown table for Paper 3."""
        report = f"## 💎 ALPHA DASHBOARD - Strategic Execution\n"
        report += f"**Snapshot Date**: {self.snapshot_date} | **System Regime**: {regime}\n\n"

        report += f"### 📊 Systemic Stress Context\n"
        status_icon = "🚨 CRITICAL" if regime == "SINGULARITY" else "✅ STABLE"
        report += f"- **Current Geometric Torsion ($T_r$ Avg)**: {current_stress:.2f}\n"
        report += f"- **Singularity Threshold (2σ)**: {limit:.2f}\n"
        report += f"- **Status**: {status_icon} (Monitoring 93-series manifold)\n\n"

        report += "### ⚡ High-Conviction Alpha Signals\n"
        report += "| Sector / Asset Cluster | PC | Stress ($T_r$) | Contagion | Signal |\n"
        report += "| :--- | :--- | :--- | :--- | :--- |\n"

        # Sorting by stress level (Dp) descending to show risk first
        sorted_metrics = self.metrics.sort_values(by='Dp', ascending=False)
        for _, row in sorted_metrics.head(15).iterrows():
            # FIX: Replaced row['Sector'] with row['Business_Group']
            report += (f"| **{row['Business_Group']}** | {row['PC']} | {row['Dp']:.2f} | "
                       f"{int(row['Contagion_Links'])} links | {row['Signal']} |\n")

        report += "\n---\n*Confidential Institutional Analysis - Alpha Geometric Engine - Paper 3 Protocol*"
        return report