# 🏛️ Phase 2 Documentation: Geometry & Factorial Analysis

The objective of this stage is to transform synchronized time series into a **Geometric Risk Atlas**. It decomposes the market manifold to identify stress sources and contagion vectors.

## 1. Data Flow (Input / Output)

To maintain the integrity of the 2-year certified logic, the Phase 2 workflow requires **3 core input files**.


### 📥 Inputs (Requirements)

1. **`series_nettoyees.csv`**: The synchronized price data file produced by Phase 1 (Stored in `data/interim/`).
2. **`euro_alternative_100.json`**: The universe configuration file defining business sectors and ticker groupings (Stored in `config/universes/`).
3. **`pc_business_profile.csv`**: The reference mapping file used to assign business labels to mathematical Principal Components (Stored in `config/static/`).

---

### 📤 Outputs (Generated Artifacts)

The engine generates three categories of artifacts within the `data/processed/{universe_id}/` directory:

#### A. Factorial Analysis (PCA Workflow)

* **`pca_loadings.csv`**: Weights of each asset within the Principal Components (essential for rebalancing and arbitrage).
* **`pca_factors.csv`**: Time series of the extracted risk factors.
* **`scaler.pkl`**: The normalization state (StandardScaler) to ensure reproducibility for future audits.

#### B. Geometric Analysis (Riemann Workflow)

* **`mvp2_ricci_results.csv`**: Historical record of Ricci Curvature and Shannon Entropy (used for early contagion detection).
* **`geometry_atlas.json`**: The master index file centralizing TSS (Total Systemic Stress) scores by sector and linking to specific archives.

#### C. Profiling Analysis (Mapping Workflow)

* **`pc_mapping_report.csv`**: Validation report of the PC factor profiling against the Business Profile reference.

---

## 2. Phase 2 Architecture

The stage is divided into two independent sub-sequences to prevent regressions:

### Step 2a: PCA & Normalization (`pca_engine.py`)

* **Action**: Calculates explained variance and reduces manifold dimensionality.
* **Rigour**: Utilizes the `data_normalizer` to convert raw prices into standardized log-returns.

### Step 2b: Slicing & Riemann (`geometry_analysis.py` + `riemann_engine.py`)

* **Action**: Slices the data into sectors (Slicing) and applies curvature metrics.
* **Rigour**: The `riemann_engine` calculates the **Rao-Fisher Distance** to measure the velocity of stress displacement within each sector.

---

## 3. Audit Protocol (Double-Writing Rule)

Every file generated in the `processed` silo must follow the persistence rule:

1. **"Latest" File**: (e.g., `pca_loadings.csv`) Always overwritten so that Phase 3 (Reporting) accesses the most recent data by default.
2. **"Archive" File**: (e.g., `pca_loadings_20260222_0800.csv`) Immutable and timestamped, allowing for an exact replay of the analysis for any specific date.
