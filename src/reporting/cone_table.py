import pandas as pd
import numpy as np

def generate_cone_matrix_table(pc_meta, pc_business_profile, sector_tss, top_n=60):
    """
    Generates the Cone Matrix (Figure 1) as a Markdown table.

    Required columns in pc_meta:
        - PC
        - Dp (normalized)

    Required columns in pc_business_profile:
        - PC
        - Business_Group

    sector_tss: dict {sector_name: TSS_value}
    """

    # --- 1. Merge PC metadata with business profile ---
    df = pc_meta.merge(pc_business_profile, on="PC", how="left")

    # --- 2. Add sector TSS ---
    df["TSS_Sector"] = df["Business_Group"].map(sector_tss).fillna(0.0)

    # --- 3. Determine High-TSS and Low-TSS thresholds ---
    sorted_tss = sorted(sector_tss.values(), reverse=True)
    high_threshold = np.percentile(sorted_tss, 70)   # top 30%
    low_threshold  = np.percentile(sorted_tss, 30)   # bottom 30%

    def classify(row):
        tss = row["TSS_Sector"]
        dp  = row["Dp"]

        if tss >= high_threshold:
            return "High‑TSS"
        elif tss <= low_threshold:
            # Check outlier condition
            if dp >= np.percentile(df["Dp"], 80):
                return "Outlier"
            return "Low‑TSS"
        else:
            return "Mid‑TSS"

    df["Class"] = df.apply(classify, axis=1)

    # --- 4. Ranking logic for selection ---
    # Priority: Low TSS + High Dp first, then High TSS
    df["Rank"] = (
            (1 - df["TSS_Sector"] / 100) * 0.6 +   # low TSS = higher rank
            df["Dp"] * 0.4                         # high Dp = higher rank
    )

    df = df.sort_values("Rank", ascending=False).head(top_n)

    # --- 5. Build Markdown table ---
    md = []
    md.append("## Figure 1 — Cone Matrix (Top 60 Components)\n")
    md.append("| PC | Dp | Sector | TSS (Sector) | Class |")
    md.append("|----|----|--------|--------------|--------|")

    for _, row in df.iterrows():
        md.append(
            f"| {row['PC']} | {row['Dp']:.2f} | {row['Business_Group']} | "
            f"{row['TSS_Sector']:.2f}% | {row['Class']} |"
        )

    md.append("\n**Legend**")
    md.append("- **Blue** = High‑TSS Components (Structural Resilience)")
    md.append("- **Orange** = Low‑TSS Components (Reduced Survival Capacity)")
    md.append("- **Red** = Outliers (High Dp + Low TSS → Imminent Geometric Risk)")

    return "\n".join(md)
