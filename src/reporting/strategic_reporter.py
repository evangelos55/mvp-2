import sys
import logging
from pathlib import Path
from datetime import datetime

import pyarrow.csv as pv
import pandas as pd
import json
import os

import matplotlib.pyplot as plt
import numpy as np

# Setup Path & Logger
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
logger = logging.getLogger("StrategicReporter")
from src.reporting.alpha_engine import AlphaGeometricEngine

class StrategicReporter:
    def __init__(self, universe_id="euro_alternative_100"):
        self.universe_id = universe_id

        # Define the source directory for processed data (Arrow/Atlas)
        self.processed_dir = PROJECT_ROOT / "data" / "processed" / universe_id  # FIX: Now assigned to the object

        # Define the output directory for reports
        self.report_dir = PROJECT_ROOT / "reports" / universe_id
        self.report_dir.mkdir(parents=True, exist_ok=True)

        # Central Storage
        self.vault = {}

        # FIX: Instantiate the engine here so it's accessible via self.alpha_engine
        self.alpha_engine = AlphaGeometricEngine()

        # Log clearly shows where the data is coming from
        logger.info(f"📂 Reporter initialized. Data source: {self.processed_dir}")
        # --- ORCHESTRATEUR PRINCIPAL (Le Workflow de 50 lignes) ---
    def run_full_report(self):
        try:
            logger.info(f"🚀 EXECUTION PIPELINE 14-STEPS: {self.universe_id}")

            # Phase 1: Data (1-4)
            self._step_1_arrow_load()
            self._step_2_sync_time()
            self._step_3_map_entities()
            self._step_4_validate_integrity()

            # Phase 2: Compute (5)
            self._step_5_compute_geometric_torsion()

            # Phase 3: Viz (6-11)
            self._step_6_viz_geometric_cone()
            self._step_6_2_sector_systemic_analysis()
            self._step_7_viz_risk_geometry_map() # <-- Le point de blocage
            self._step_8_viz_sector_heatmaps()
            self._step_9_viz_systemic_stress()
            self._step_10_viz_correlation_nodes()
            self._step_11_viz_alpha_dashboard()

            # Phase 4: Delivery (12-14)
            self._step_12_generate_markdown()
            self._step_13_export_pdf_report()
            self._step_14_finalize_report()

            logger.info("🏆 PIPELINE PHASE 3 SUCCESSFUL")
            return True
        except Exception as e:
            logger.error(f"❌ PIPELINE FAILURE at Step: {e}", exc_info=True)
            return False

    # --- IMPLEMENTATION DES METHODES (Délégation) ---

    # --- [STEPS 1-4] DATA LAYER ---
    def _step_1_arrow_load(self):
        """[STEP 1] DYNAMIC DATA INGESTION"""

        logger.info(f"--- [STEP 1] LOADING LATEST DATA & PROFILES ---")

        try:
            # 1. Chargement du Profile Business (Généré en Phase 2)
            profile_path = self.processed_dir.parent / "pc_business_profile.csv"
            if not profile_path.exists():
                raise FileNotFoundError(f"Missing business profile at {profile_path}")
            self.vault["pc_profile"] = pd.read_csv(profile_path)

            # 2. Recherche de l'Atlas et de la PCA (Latest timestamp)
            atlas_files = list(self.processed_dir.glob("geometry_atlas_*.json"))
            factors_files = list(self.processed_dir.glob("pca_factors_*.csv"))
            loadings_files = list(self.processed_dir.glob("pca_loadings_*.csv"))

            if not atlas_files or not factors_files:
                raise FileNotFoundError(f"No data files found in {self.processed_dir}")

            latest_atlas = max(atlas_files, key=os.path.getmtime)
            latest_factors = max(factors_files, key=os.path.getmtime)
            latest_loadings = max(loadings_files, key=os.path.getmtime)

            # 3. Ingestion dans le Vault
            with open(latest_atlas, 'r') as f:
                self.vault["atlas"] = json.load(f)

            self.vault["pca_factors"] = pv.read_csv(latest_factors).to_pandas()
            self.vault["pca_loadings"] = pv.read_csv(latest_loadings).to_pandas()

            self.vault["asset_metadata"] = pd.read_csv(
                PROJECT_ROOT / "data" / "reference" / "asset_metadata.csv"
            )

            labels_path = PROJECT_ROOT / "config" / "reporting" / "labels-europe.json"
            with open(labels_path, "r") as f:
                self.vault["labels"] = json.load(f)

            logger.info(f"✅ Vault Sync Success: Using {latest_atlas.name}")
        except Exception as e:
            logger.error(f"💥 Step 1 Ingestion Failure: {str(e)}")
            raise e

    def _step_2_sync_time(self):
        """
        [STEP 2] TEMPORAL ALIGNMENT
        Ensures that the PCA factors and returns share the same time index.
        """
        logger.info("--- [STEP 2] SYNCING TEMPORAL COORDINATES ---")

        try:
            # On récupère les facteurs (les coordonnées dans le temps)
            factors = self.vault["pca_factors"]

            if 'Date' in factors.columns:
                # On s'assure que la date est au bon format pour les calculs de torsion
                factors['Date'] = pd.to_datetime(factors['Date'])
                # RE-INJECTION : On s'assure que le Vault contient le DataFrame avec les dates typées
                self.vault["pca_factors"] = factors

                self.vault["start_date"] = factors['Date'].min().strftime('%Y-%m-%d')
                self.vault["end_date"] = factors['Date'].max().strftime('%Y-%m-%d')

                # Snapshot = dernière date disponible
                self.snapshot_date = self.vault["end_date"]
                self.vault["snapshot_date"] = self.snapshot_date

                logger.info(f"✅ Time Horizon synced: {self.vault['start_date']} to {self.vault['end_date']}")
            else:
                logger.warning("⚠️ No Date column found in factors. Using index-based alignment.")

        except Exception as e:
            logger.error(f"💥 Step 2 Sync Failure: {str(e)}")
            raise e

    def _step_3_map_entities(self):
        """[STEP 3] MAPPING GEOMETRIC ENTITIES"""
        logger.info("--- [STEP 3] LINKING PC TO BUSINESS GROUPS ---")

        # On utilise le profil chargé à l'étape 1 pour mapper PC -> Secteur
        df_prof = self.vault["pc_profile"]
        self.vault["pc_to_group"] = dict(zip(df_prof['PC'], df_prof['Business_Group']))

        logger.info(f"✅ Step 3: Mapped {len(self.vault['pc_to_group'])} dimensions.")

    def _step_4_validate_integrity(self):
        """
        [STEP 4] GEOMETRIC INTEGRITY & SYSTEMIC ENTROPY.
        - Extracts TSS scores from the Atlas for macro relief.
        - Computes Shannon Entropy via AlphaEngine to pilot the cone's apex aspiration.
        - Comments in English as requested.
        """
        logger.info("--- [STEP 4] EXTRACTING TSS RELIEF & SYSTEMIC ENTROPY ---")

        try:
            # 1. Macro Analysis: Extraction of TSS scores from the Atlas (Phase 2)
            # These scores represent the 'relief' or intensity of each sector.
            atlas = self.vault.get("atlas")
            if not atlas:
                raise ValueError("Geometric Atlas missing from Vault. Check Phase 2 outputs.")

            self.vault["sector_tss"] = {}
            for key, data in atlas.items():
                if isinstance(data, dict) and "metrics" in data:
                    # Convert to percentage for reporting clarity (e.g., 0.261 -> 26.10%)
                    self.vault["sector_tss"][key] = data["metrics"].get("tss_score", 0.0) * 100

            # 2. Micro Analysis: Calculating Systemic Entropy (Shannon)
            # The Shannon Entropy acts as the 'pilot' for the cone coordinates in Step 5.
            # Low Entropy = System concentration = Aspiration toward the apex (r -> 0).
            factors_df = self.vault.get("pca_factors")

            # Delegating the calculus to the AlphaEngine to keep the orchestrator agnostic
            self.vault["system_entropy"] = self.alpha_engine.compute_shannon_entropy(factors_df)

# 3. Logging results for the audit trail
            max_tss = max(self.vault["sector_tss"].values()) if self.vault["sector_tss"] else 0
            logger.info(f"✅ Step 4: Systemic Entropy calculated: {self.vault['system_entropy']:.4f}")
            logger.info(f"✅ Step 4: Relief hierarchy ready. Max intensity: {max_tss:.2f}%")

        except Exception as e:
            logger.error(f"💥 Step 4 Failure: {str(e)}")
            raise e
    def _step_5_compute_geometric_torsion(self):
        """[STEP 5] GEOMETRIC TORSION - English Comments"""
        logger.info("--- [STEP 5] EXECUTING GEOMETRIC TORSION ---")
        try:
            # 1. Extraction with explicit conversion to avoid ChunkedArray errors
            factors_df = self.vault["pca_factors"].copy()
            loadings_df = self.vault["pca_loadings"].copy()

            # Ensure no Arrow-backed types remain for the matrix math
            factors_df = factors_df.convert_dtypes()
            loadings_df = loadings_df.convert_dtypes()

            # 2. Call Engine
            results = self.alpha_engine.execute_alpha_pipeline(
                factors_df=factors_df,
                loadings_df=loadings_df,
                sector_tss=self.vault["sector_tss"],
                pc_to_group=self.vault["pc_to_group"]
            )

            if results is None:
                raise ValueError("Alpha Engine returned None. Check internal engine logs.")

            # 3. Store results
            self.vault.update(results)
            logger.info("✅ Step 5: Torsion completed successfully.")

        except Exception as e:
            logger.error(f"💥 Step 5 Torsion Failure: {str(e)}")
            raise e

    def _step_6_viz_geometric_cone(self):
        """
        [STEP 6] FIGURE 1 — Cone Matrix (Markdown Table)
        Enrichissement propre des métriques avant toute analyse systémique.
        """

        from src.reporting.cone_table import generate_cone_matrix_table
        logger.info("--- [STEP 6] BUILDING FIGURE 1 — CONE MATRIX TABLE ---")

        # 1. Chargement des objets de base
        metrics_df = self.vault["metrics"].copy()          # PC, Dp, Class, Velocity, Outflow
        pc_profile = self.vault["pc_profile"].copy()       # PC, Business_Group, TopAsset
        asset_meta = self.vault["asset_metadata"].copy()   # Asset, Country, Continent
        sector_tss_dict = self.vault["sector_tss"]         # dict: Business_Group -> TSS

        # 2. sector_tss (dict) → DataFrame propre
        sector_tss_df = pd.DataFrame(
            [(k, v) for k, v in sector_tss_dict.items()],
            columns=["Business_Group", "TSS"]
        )

        # 3. PC → Business_Group + TopAsset (profil business)
        metrics_df = metrics_df.merge(
            pc_profile[["PC", "Business_Group", "Top_Asset"]],
            on="PC",
            how="left"
        )

        # 4. Business_Group → TSS (survie sectorielle)
        metrics_df = metrics_df.merge(
            sector_tss_df,
            on="Business_Group",
            how="left"
        )

        # 5. Top_Asset → Country + Continent (dimension internationale)
        metrics_df = metrics_df.merge(
            asset_meta[["Asset", "Country", "Continent"]],
            left_on="Top_Asset",
            right_on="Asset",
            how="left"
        ).drop(columns=["Asset"])

        def classify(row):
            tss = row["TSS"]
            dp  = row["Dp"]

            # seuils globaux
            high_threshold = metrics_df["TSS"].quantile(0.70)
            low_threshold  = metrics_df["TSS"].quantile(0.30)

            if tss >= high_threshold:
                return "High‑TSS"
            elif tss <= low_threshold:
                if dp >= metrics_df["Dp"].quantile(0.80):
                    return "Outlier"
                return "Low‑TSS"
            else:
                return "Mid‑TSS"

        metrics_df["Class"] = metrics_df.apply(classify, axis=1)


        # 6. Reinjection dans le Vault
        self.vault["metrics"] = metrics_df
        logger.info("✅ STEP 6: Metrics enriched with Business_Group, TSS, Country, Continent.")

        # 7. Génération de la Figure 1 (table Markdown)
        md_table = generate_cone_matrix_table(
            pc_meta=metrics_df,
            pc_business_profile=pc_profile,
            sector_tss=sector_tss_dict,
            top_n=60
        )

        output_path = self.report_dir / "fig1_cone_matrix.md"
        with open(output_path, "w") as f:
            f.write(md_table)

        self.vault["fig1_markdown"] = md_table
        logger.info(f"✅ FIG1: Cone Matrix table generated at {output_path}")





# ------------------------------------------------------------
    # STEP 6.2 — ANALYSE SECTORIELLE SYSTÉMIQUE
    # ------------------------------------------------------------

    def _step_6_2_sector_systemic_analysis(self):
        """
        STEP 6.2:
        - Partir des PC (metrics)
        - Ajouter Business_Group + Top_Asset
        - Ajouter Country + Continent
        - Ajouter TSS sectoriel (doit être dans metrics_df)
        - Calculer un SystemicScore
        - Identifier 1 leader systémique par secteur
        - Sauvegarder dans le Vault
        """

        import pandas as pd
        import numpy as np

        logger.info("--- [STEP 6.2] SECTOR-LEVEL SYSTEMIC ANALYSIS ---")

        # ------------------------------------------------------------
        # 1. Charger les données depuis le Vault
        # ------------------------------------------------------------
        if "metrics" not in self.vault:
            raise KeyError("metrics missing from Vault")

        if "pc_profile" not in self.vault:
            raise KeyError("pc_profile missing from Vault")

        if "asset_metadata" not in self.vault:
            raise KeyError("asset_metadata missing from Vault")

        metrics_df = self.vault["metrics"].copy()
        pc_profile = self.vault["pc_profile"].copy()
        asset_meta = self.vault["asset_metadata"].copy()

        print("\n[DEBUG] metrics_df.columns:", list(metrics_df.columns))
        print("[DEBUG] pc_profile.columns:", list(pc_profile.columns))
        print("[DEBUG] asset_meta.columns:", list(asset_meta.columns))

        if "Top_Asset" not in metrics_df.columns:
            raise RuntimeError("[DEBUG] Top_Asset ABSENT dans metrics_df AVANT tout merge en Step 6.2")

    # ------------------------------------------------------------
        # 2. Vérifier que TSS est présent (sinon Step 6.1 doit être corrigé)
        # ------------------------------------------------------------
        if "TSS" not in metrics_df.columns:
            logger.error("❌ STEP 6.2: Missing TSS column in metrics_df. "
                         "Ensure Step 6.1 merges sector_tss into metrics.")
            raise KeyError("TSS")

        # ------------------------------------------------------------
        # 3. Construire df = metrics + business profile + asset metadata
        # ------------------------------------------------------------
        df = metrics_df.copy()
        print("[DEBUG] df.columns après merge metrics_df + pc_profile:", list(df.columns))

        if "Top_Asset" not in df.columns:
            raise RuntimeError("[DEBUG] Top_Asset ABSENT dans df APRÈS merge metrics_df + pc_profile")

        df = df.merge(
            asset_meta[["Asset", "Sector", "Country", "Continent"]],
            left_on="Top_Asset",
            right_on="Asset",
            how="left"
        )

        # We rename 'Sector' to 'Asset_Sector' to align with the internal pipeline,
        # which consistently expects 'Asset_Sector' while the source metadata exposes 'Sector'.
        # This preserves the original data model while ensuring downstream compatibility.

        df = df.rename(columns={"Sector": "Asset_Sector"})


        # ------------------------------------------------------------
        # 4. Normalisations robustes
        # ------------------------------------------------------------
        df["TSS_norm"] = df["TSS"] / df["TSS"].max() if df["TSS"].max() > 0 else 0

        if "Velocity" in df.columns and df["Velocity"].abs().max() > 0:
            df["Velocity_norm"] = df["Velocity"] / df["Velocity"].abs().max()
        else:
            df["Velocity_norm"] = 0

        if "Outflow" in df.columns and df["Outflow"].abs().max() > 0:
            df["Outflow_norm"] = df["Outflow"] / df["Outflow"].abs().max()
        else:
            df["Outflow_norm"] = 0

        # ------------------------------------------------------------
        # 5. Poids de classe
        # ------------------------------------------------------------
        class_map = {
            "Outlier": 1.0,
            "Low‑TSS": 0.7,
            "Low-TSS": 0.7,
            "Mid‑TSS": 0.4,
            "Mid-TSS": 0.4,
            "High‑TSS": 0.2,
            "High-TSS": 0.2,
        }
        df["ClassWeight"] = df["Class"].map(class_map).fillna(0.2)

        # ------------------------------------------------------------
        # 6. Score systémique
        # ------------------------------------------------------------
        df["SystemicScore"] = (
                0.4 * df["ClassWeight"]
                + 0.2 * df["Dp"]
                + 0.1 * (1 - df["TSS_norm"])
                + 0.15 * df["Velocity_norm"]
                + 0.15 * df["Outflow_norm"]
        )

        # ------------------------------------------------------------
        # 7. Leader systémique par secteur
        # ------------------------------------------------------------
        leaders = (
            df.sort_values("SystemicScore", ascending=False)
            .groupby("Business_Group", as_index=False)
            .head(1)
            .reset_index(drop=True)
        )

        # --- Add Country + Continent to leaders (needed for FIG2 legend) ---
        leaders = leaders.merge(
            metrics_df[["PC", "Country", "Continent"]],
                on="PC",
                how="left"
        )

        logger.info(f"[6.2] BEFORE MERGE — df columns: {list(df.columns)}")
        logger.info(f"[6.2] asset_meta columns: {list(asset_meta.columns)}")

        leaders = leaders.merge(
            df[["PC", "Asset_Sector"]],
            on="PC",
            how="left"
        )
        logger.info(f"[6.2] AFTER MERGE — df columns: {list(df.columns)}")

        # ------------------------------------------------------------
        # 8. Zones (Epicentre / Contagion / Periphery)
        # ------------------------------------------------------------
        scores = leaders["SystemicScore"]
        q_core = scores.quantile(0.80)
        q_cont = scores.quantile(0.40)

        def classify_zone(score):
            if score >= q_core:
                return "EPICENTRE"
            if score >= q_cont:
                return "CONTAGION"
            return "PERIPHERY"

        leaders["Zone"] = leaders["SystemicScore"].apply(classify_zone)

        # ------------------------------------------------------------
        # 9. Sauvegarde dans le Vault
        # ------------------------------------------------------------
        self.vault["sector_systemic"] = leaders

        logger.info(f"✅ STEP 6.2: Sector systemic leaders identified: {len(leaders)} sectors")

    # ------------------------------------------------------------
    # STEP 7 — FIGURE 2: RISK GEOMETRY MAP (SECTOR CONTAGION)
    # ------------------------------------------------------------

    def _step_7_viz_risk_geometry_map(self):
        """
        [STEP 7] FIGURE 2 — Sector Contagion Map
        - Use sector-level leaders from STEP 6.2
        - Use contagion matrix (PC-level) but restricted to leaders
        - Produce a sector contagion map (Figure 2)
        """
        from src.viz.risk_map import plot_risk_geometry_map

        logger.info("--- [STEP 7] BUILDING FIGURE 2 — SECTOR CONTAGION MAP ---")

        # 1. Inputs from Vault
        leaders = self.vault["sector_systemic"].copy()   # output of STEP 6.2
        contagion_matrix = self.vault["contagion_matrix"]  # full PC x PC contagion
        metrics_df = self.vault["metrics"].copy()

        # Ensure we have PC list in the same order as contagion_matrix
        # Assume metrics_df is indexed in the same order as contagion_matrix rows/cols
        pc_order = metrics_df["PC"].tolist()
        pc_to_idx = {pc: i for i, pc in enumerate(pc_order)}

        # 2. Build submatrix for leaders only
        leader_pcs = leaders["PC"].tolist()
        valid_pcs = [pc for pc in leader_pcs if pc in pc_to_idx]

        if not valid_pcs:
            logger.warning("⚠️ STEP 7: No valid leader PCs found in contagion matrix index.")
            return

        idx = [pc_to_idx[pc] for pc in valid_pcs]
        C_sub = contagion_matrix[np.ix_(idx, idx)]

        # 3. Build a compact pc_meta for the plotting function
        # We keep only leaders, with their systemic info
        pc_meta = leaders.set_index("PC").loc[valid_pcs].reset_index()

        # 3.1 We are centering the leader

        pc_meta = pc_meta.sort_values("SystemicScore", ascending=False)
        pc_meta.loc[pc_meta.index[0], "x"] = 0
        pc_meta.loc[pc_meta.index[0], "y"] = 0




# 4. Labels dictionary (institutional + dynamic overrides)

        # 4.1 Dynamic sector colors for leaders

        logger.info(f"[7] pc_meta columns: {list(pc_meta.columns)}")

        # Prefer Asset_Sector if present, otherwise fall back to Business_Group
        sector_col = "Asset_Sector" if "Asset_Sector" in pc_meta.columns else "Business_Group"
        logger.info(f"[7] Using sector column for colors: {sector_col}")

        unique_sectors = pc_meta["Asset_Sector"].unique().tolist()
        sector_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_sectors)))
        sector_color_map = {s: sector_colors[i] for i, s in enumerate(unique_sectors)}

        # 4.2 Load full institutional labels from Vault
        labels = self.vault["labels"].copy()

        # 4.3 Override only the sector colors (leaders)
        labels["sectors"] = sector_color_map

        # 4.4 Keep continents from labels.json (do NOT override)
        # labels["continents"] already exists and is correct

        # 4.5 Update title for this specific figure
        labels["titles"]["fig2"] = "Risk Geometry Map — Sector Contagion"

        # 4.5 Update title for this specific figure
        output_path = self.report_dir / "fig2_risk_map.png"
        # 5. Call plotting function (sector-level)
        ok = plot_risk_geometry_map(
            contagion_matrix=C_sub,
            pc_meta=pc_meta,
            labels=labels,
            snapshot_date=self.snapshot_date,
            max_links_per_pc=3,
            save_path=self.report_dir / "fig2_risk_map.png"
        )
        if ok:
            self.vault["fig2_path"] = output_path
            logger.info(f"✅ FIG2: Sector Contagion Map generated at {output_path}")
        else:
            logger.warning("⚠️ FIG2: Risk Map could not be generated.")

    def _step_8_viz_sector_heatmaps(self): pass
    def _step_9_viz_systemic_stress(self): pass
    def _step_10_viz_correlation_nodes(self): pass
    def _step_11_viz_alpha_dashboard(self): pass
    def _step_12_generate_markdown(self): pass
    def _step_13_export_pdf_report(self): pass

    def _step_14_finalize_report(self):
        """
        [STEP 14] REPORT FINALIZATION
        Performs a global integrity check on generated assets and cleans up the Vault.
        """
        logger.info("--- [STEP 14] FINALIZING PAPER 3 REPORT ---")

        try:
            # 1. Validation of generated assets
            # We check if the core figures (Cone and Risk Map) were successfully archived
            expected_files = ["fig1_cone.png", "fig2_risk_map.png"]
            missing_files = []

            for file_name in expected_files:
                file_path = self.report_dir / file_name
                if not file_path.exists():
                    missing_files.append(file_name)

            if missing_files:
                logger.warning(f"⚠️ Warning: Some figures were not found: {', '.join(missing_files)}")
            else:
                logger.info(f"✅ All {len(expected_files)} primary figures validated in {self.report_dir}")

            # 2. Memory Cleanup
            # Clearing the Vault to free up RAM after the 93-dimension calculus
            self.vault.clear()

            # 3. Final Log Output
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"🏆 [SUCCESS] Report Generation Completed at {timestamp}")
            print(f"\n✨ STRATEGIC REPORT READY: {self.report_dir}\n")

        except Exception as e:
            logger.error(f"💥 Step 14 Finalization Failure: {str(e)}")
            raise e

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    StrategicReporter().run_full_report()