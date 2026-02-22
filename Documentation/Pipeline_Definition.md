**Project OMAV-MVP2: Geometric Alpha Architecture**

**1. Project Overview**
This project implements a multi-step industrial pipeline for systemic risk analysis and strategic alpha generation using Riemannian Geometry and PCA.

The architecture is designed for auditability, scalability (multi-universe support), and strict data lineage.

**2. Project Directory Structure**
mvp-2/
├── config/                         # TRUTH SOURCE (Configuration)
│   ├── universes/                  # One JSON per project (e.g., sp500, euro_alt_100)
│   ├── reporting/                  # Visual parameters & UI labels
│   └── schema/                     # Data contracts for audit validation
│
├── data/                           # PERSISTENCE (Data Silos)
│   ├── raw/                        # EXTRACTION (Immutable original series)
│   │   └── {universe_id}/          # e.g., euro_alternative_100/raw_prices.csv
│   ├── interim/                    # CLEANING (Aligned & Normalized series)
│   │   └── {universe_id}/          # Ready for mathematical analysis
│   ├── processed/                  # ANALYSIS (Mathematical Artifacts)
│   │   └── {universe_id}/          # PCA Factors, Loadings, Ricci Matrix, Contagion
│   └── reference/                  # BUSINESS (Exogenous Mappings)
│       ├── sector_map.csv          # Asset-to-Sector mapping
│       └── asset_metadata.csv      # Descriptive metadata
│
├── reports/                        # EXECUTION (Final Deliverables)
│   └── RUN_{ID}_{TIMESTAMP}/       # Unique timestamped folder per execution
│       ├── charts/                 # Generated PNG/HTML visualizations
│       ├── logs/                   # Full execution trace for audit
│       └── alpha_report.pdf        # Final strategic document
│
├── src/                            # CORE LOGIC (Software Bricks)
│   ├── factory/                    # Script 1: Data Extraction (Yahoo Query/Screener)
│   ├── analytics/                  # Script 2: Geometry & PCA Engines
│   ├── reporting/                  # Script 3: Alpha Engines & Strategic Interpretation
│   ├── data/                       # I/O & Path Resolution (Arrow/Context Management)
│   └── viz/                        # Rendering & Plotting Engines
│
└── main_orchestrator.py            # Single entry point for the pipeline


**3. **Data Lifecycle & Audit Trail****
To ensure the integrity of the results, data flows through four distinct states of maturity:
Maturity Level,Directory,Ownership,Audit Purpose
Raw,data/raw/,Script 1,Prove source data origin (unmodified).
Interim,data/interim/,Script 1,"Trace cleaning, alignment, and normalization logic."
Processed,data/processed/,Script 2,"Isolate mathematical artifacts (Ricci, PCA) from business logic."
Reference,data/reference/,Manual/Static,Ensure consistency in sector/asset classification.
**4. **Pipeline Execution****
**Key Execution Principles**

1. **Project Isolation:** Every universe (project) operates in its own subdirectory within the data/ silos. This prevents data leakage or overwriting between different market analyses
2. **Zero Hardcoding:** Paths are resolved dynamically at runtime using the ProjectContext manager, based on the universe_id provided to the orchestrator.
3. **Artifact Dependency:** The Reporting phase (Script 3) consumes artifacts from the processed folder. This allows for re-running reports without re-calculating heavy geometric metrics.
4. **Auditability:** Every generated report in the reports/ directory is a "Time Capsule" containing the specific logs and figures derived from the artifacts of that run.
