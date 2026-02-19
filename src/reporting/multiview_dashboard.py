"""
SYNOPSIS:
Generates the Multi-View Alpha Dashboard by querying the AlphaGeometricEngine.
This module creates a 4-quadrant split to visualize geographic and scale-based 
geometric stress.
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
import os
import logging

logger = logging.getLogger("MultiviewDashboard")

def generate_alpha_dashboard(engine, full_ricci_matrix, save_path):
    try:
        logger.info("🎨 Constructing Multi-View Split Dashboard...")
        fig = plt.figure(figsize=(20, 12))
        gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], width_ratios=[1.2, 1])

        # --- 1. QUADRANT A: GLOBAL MANIFOLD (Top Left) ---
        ax0 = plt.subplot(gs[0, 0])
        sns.heatmap(full_ricci_matrix, cmap="RdYlGn", center=0, ax=ax0, cbar=False)
        ax0.set_title("GLOBAL GEOMETRIC STRUCTURE (93 Dimensions)", fontsize=14, fontweight='bold')

        # --- 2. QUADRANT B: GEOGRAPHIC SPLIT (Top Right) ---
        # Focus: Portugal vs Germany interaction
        portugal_idx = engine.query_split("Country", "Portugal")
        germany_idx = engine.query_split("Country", "Germany")
        combined_idx = portugal_idx + germany_idx
        
        ax1 = plt.subplot(gs[0, 1])
        if combined_idx:
            sub_matrix = engine.get_sub_matrix(full_ricci_matrix, combined_idx)
            sns.heatmap(sub_matrix, cmap="seismic", center=0, ax=ax1)
            ax1.set_title("SPLIT: PORTUGAL vs GERMANY CORRIDOR", fontsize=12)
        
        # --- 3. QUADRANT C: SCALE SPLIT (Bottom Left) ---
        # Focus: Startup vs Large Cap contagion
        startup_idx = engine.query_split("Size", "Startup")
        large_idx = engine.query_split("Size", "Large Cap")
        scale_idx = startup_idx + large_idx
        
        ax2 = plt.subplot(gs[1, 0])
        if scale_idx:
            scale_matrix = engine.get_sub_matrix(full_ricci_matrix, scale_idx)
            sns.heatmap(scale_matrix, cmap="coolwarm", center=0, ax=ax2)
            ax2.set_title("SPLIT: STARTUP LIQUIDITY vs LARGE CAP STABILITY", fontsize=12)

        # --- 4. QUADRANT D: RELATIVE SURVIVAL (Bottom Right) ---
        ax3 = plt.subplot(gs[1, 1])
        # Comparison of Mean Ricci (Curvature) per Country
        countries = ["Portugal", "Germany", "France", "Spain"]
        means = []
        for c in countries:
            idx = engine.query_split("Country", c)
            val = full_ricci_matrix[np.ix_(idx, idx)].mean() if idx else 0
            means.append(val)
            
        ax3.bar(countries, means, color=['#2ecc71', '#e74c3c', '#3498db', '#f1c40f'])
        ax3.set_title("LOCAL GEOMETRIC RESILIENCE (Mean Ricci)", fontsize=12)
        ax3.axhline(0, color='black', lw=1)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Multiview Dashboard saved to: {save_path}")
        plt.close()

    except Exception as e:
        logger.error(f"Dashboard generation failed: {str(e)}")