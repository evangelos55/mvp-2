```
📘 Memo — Phase 3 Figures Specification
Cone Matrix (Figure 1) & Contagion Map (Figure 2)
Author: Trident‑AI
Purpose: Institutional visualization of systemic survival geometry and contagion dynamics.
```

```
---
## Figure 1 — Cone Matrix (Survival Geometry Table)
Objective
Provide a structured, scalable, and institutionally readable representation of the system’s survival geometry.
The Cone Matrix replaces the circular cone layout with a tabular heatmap, enabling the display of up to 60 components without loss of clarity.
---
Selection Rule
“Figure 1 displays the top 60 components ranked by sectoral TSS and geometric proximity to the stability wall.”
Components are selected using the following criteria:
1. Sectoral TSS (Topological Survival Score)
	◦ High‑TSS sectors → structural resilience
	◦ Low‑TSS sectors → reduced survival capacity
2. Dp (Geometric Distance to the Stability Wall)
	◦ High Dp → closer to the wall
	◦ Low Dp → deeper inside the stability region
3. Outlier Definition
	◦ A component is classified as an Outlier if:
		▪︎ it belongs to a low‑TSS sector, and
		▪︎ it exhibits high Dp relative to the selected set.
---
Displayed Table Structure
```

```
## Figure 2 — Contagion Map (Top 15–20 Stressed Components)

| PC | Sector | Stress Score | Ricci | Velocity | Contagion Degree | Class |
|----|--------|--------------|--------|----------|-------------------|--------|
| PC17 | ENERGY_CONTAGION_AXIS | 0.91 | -0.72 | +0.14 | High | **Outlier** |
| PC22 | ENERGY_CONTAGION_AXIS | 0.88 | -0.69 | +0.11 | High | **Outlier** |
| PC40 | BANKING_LIQUIDITY_NORTH | 0.77 | -0.55 | +0.09 | Medium | Low‑TSS |
| PC57 | REAL_ESTATE_GERMANY | 0.74 | -0.48 | +0.07 | Medium | Low‑TSS |
| PC09 | REAL_ESTATE_PORTUGAL | 0.63 | -0.32 | +0.05 | Medium | High‑TSS |
| PC33 | REAL_ESTATE_FRANCE | 0.59 | -0.28 | +0.04 | Low | Low‑TSS |
| PC82 | EQUITY_BENCHMARKS | 0.41 | -0.12 | +0.02 | Low | High‑TSS |
| ... | ... | ... | ... | ... | ... | ... |

**Legend**  
- **Stress Score** = composite metric (Ricci fragility + velocity + contagion intensity)  
- **Class** = High‑TSS / Low‑TSS / Outlier  
- **Nodes in the graph** = PC only (PC17, PC22, …)  
- **Edges** = contagion links above 90th percentile of Rao matrix
## Figure 1 — Cone Matrix (Top 60 Components)

| PC | Dp | Sector | TSS (Sector) | Class |
|----|----|--------|--------------|--------|
| PC01 | 0.42 | GLOBAL_RETURN_ANCHORS | 18.97% | High‑TSS |
| PC03 | 0.71 | REAL_ESTATE_GERMANY | 12.44% | Low‑TSS |
| PC09 | 0.85 | REAL_ESTATE_PORTUGAL | 26.10% | High‑TSS |
| PC17 | 0.92 | ENERGY_CONTAGION_AXIS | 8.61% | **Outlier** |
| PC22 | 0.88 | ENERGY_CONTAGION_AXIS | 8.61% | **Outlier** |
| PC33 | 0.39 | REAL_ESTATE_FRANCE | 5.20% | Low‑TSS |
| PC40 | 0.77 | BANKING_LIQUIDITY_NORTH | 4.12% | Low‑TSS |
| PC57 | 0.63 | REAL_ESTATE_GERMANY | 12.44% | Low‑TSS |
| PC71 | 0.54 | REAL_ESTATE_GERMANY | 12.44% | Low‑TSS |
| PC82 | 0.31 | EQUITY_BENCHMARKS | 19.87% | High‑TSS |
| ... | ... | ... | ... | ... |

**Legend**  
- **Blue** = High‑TSS Components (Structural Resilience)  
- **Orange** = Low‑TSS Components (Reduced Survival Capacity)  
- **Red** = Outliers (High Dp + Low TSS → Imminent Geometric Risk)





Color Encoding (Heatmap)
• High‑TSS Components → Blue (structural resilience)
• Low‑TSS Components → Orange (reduced survival capacity)
• Outliers → Red (high Dp + low TSS → imminent geometric risk)
---
Caption (for Paper 3)
“The Cone Matrix highlights the 60 most relevant components, ranked by sectoral TSS and geometric proximity to the stability wall. Outliers are defined as components belonging to low‑TSS sectors and simultaneously exhibiting high Dp values, indicating imminent geometric risk.”
---
## Figure 2 — Contagion Map (Stress Propagation Graph)
Objective
Reveal the direct contagion channels between the most stressed components of the system.
This figure focuses on clarity, not completeness.
---
Selection Rule
“Figure 2 focuses on the top 15–20 most stressed components, selected based on geometric stress indicators (Ricci fragility, propagation velocity, and contagion intensity).”
Stress indicators include:
• Ricci curvature (directional fragility)
• Propagation velocity (movement toward the wall)
• Contagion intensity (Rao distance‑based coupling)
---
Graph Structure
• Nodes: selected PCs (15–20)
• Node Color: same classification as Figure 1
	◦ Blue = High‑TSS
	◦ Orange = Low‑TSS
	◦ Red = Outlier
• Edges: contagion links above the 90th percentile of the Rao distance matrix
• Node Label: PC number only (PC17, PC43, …)
• Supplementary Table (optional):
PC, Sector, Stress Score, Ricci, Velocity
---
Caption (for Paper 3)
“The Contagion Map isolates the 15–20 most stressed components and displays the dominant contagion channels derived from the Rao distance matrix. This focused view highlights the primary pathways through which systemic stress propagates.”
---
## Summary


```
