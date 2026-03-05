import pandas as pd
import numpy as np
import logging
import os
import sys

from datetime import datetime
from config import SETTINGS 


from src.pc_mapping import build_pc_profile
from src.viz.risk_map import plot_risk_geometry_map



# --- 1. Path Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)


  # --- Apply global date filter ---
start = pd.to_datetime(SETTINGS["START_DATE"])
end = pd.to_datetime(SETTINGS["END_DATE"])

# --- 2. Module Imports ---
try:
    from src import viz
    import src.signal_analysis as sa
    import src.manifold_geometry as mg
    from src.manifold_geometry import compute_dp_per_factor
    import src.indicators as ind
    from src.gold_model import compute_and_save_gold_price
except ModuleNotFoundError as e:
    print(f" ❌ Critical Error: Could not find MVP2 modules in {SRC_DIR}. {e}")
    sys.exit(1)

# --- 3. Logging Setup ---
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("logs/ricci_predictor_mvp2.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_ricci_pipeline(input_path):
    """
    Orchestration for MVP 2
    Multiple Pipeline.
    """
    logger.info("🚀 Starting pipeline )")
    
    try:
        # 0. Retrieve the Theoretical Dimension from config
        # This value is your "Source of Truth" for the research design.
        theoretical_dim = SETTINGS.get("TOTAL_DIMENSIONS", 77)
        
        # --- 1. Load Data ---
        factors_path = "data/reference/pca_factors_data_world.csv"
        loadings_path = "data/reference/pca_loadings_world.csv"
        if not os.path.exists(factors_path):
            logger.error(" ❌ PCA factors not found. Run PCA engine first.")
            return
        if not os.path.exists(loadings_path):
            logger.error(" ❌ PCA loadings not found. Export PCA loadings first.")
            return
        df_factors = pd.read_csv(factors_path, index_col=0, parse_dates=True)
        df_factors = df_factors[(df_factors.index >= start) & (df_factors.index <= end)]
        #--- Load sector & continent reference mappings ---
        try:
            logger.info("Loading sector and continent reference tables...")

            df_sector = pd.read_csv("data/reference/sector_map.csv")
            df_cont   = pd.read_csv("data/reference/continent_map.csv")

            sector_map = dict(zip(df_sector["Asset"], df_sector["Sector"]))
            continent_map = dict(zip(df_cont["Asset"], df_cont["Continent"]))

            logger.info("Reference mappings loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load reference mappings: {e}", exc_info=True)
            return

       # Load Loadings to drive the manifold dimensions
        df_loadings = pd.read_csv(loadings_path, index_col=0)
        actual_dim = df_loadings.shape[0]  # This is your real dim
        
        # --- Build PC → Sector / Continent profile ---
        try:
            logger.info("🔎 Building PC profile (sector + continent)...")

            pc_profile = build_pc_profile(
            df_loadings=df_loadings,
            sector_map=sector_map,
            continent_map=continent_map,
            top_k=5
            )
            if pc_profile is None or pc_profile.empty:
                logger.error("❌ PC profile is empty. Risk Geometry Map will be skipped.")
            else:
                logger.info("✅ PC profile built successfully.")

        except Exception as e:
            logger.error(f"❌ Failed to build PC profile: {e}", exc_info=True)
            pc_profile = None

        # --- Security Dimension Check ---
        logger.info(f"🔍 Dimension Sync: Config Theory ({theoretical_dim}) vs Data Reality ({actual_dim})")
        
        if actual_dim != theoretical_dim:
            logger.warning(f"⚠️ Gap: {theoretical_dim - actual_dim} series excluded due to missing data.")
        else:
            logger.info("✅ Full dimension match.")

        if not os.path.exists(input_path):
            logger.error(f" ❌ Input file missing: {input_path}")
            return
        df_raw = pd.read_csv(input_path, index_col=0, parse_dates=True)
        df_raw = df_raw[(df_raw.index >= start) & (df_raw.index <= end)]
        
        # --- Update Global Geometry Variables ---
        # We use actual_dim to ensure all Ricci matrices are (44x44)
        N_assets = actual_dim 
        N_pcs = df_loadings.shape[1] 
        
        logger.info(f"🚀 Manifold pipeline initialized for {N_assets} assets and {N_pcs} components.")

        # --- Compute returns ---
        # --- 1. Align & Clean ---
        active_assets = df_loadings.index.tolist()
        df_sync = df_raw[active_assets].dropna() 

        logger.info(f"📊 Rows after sync: {len(df_sync)}")

        # --- 2. Bypass Log-Returns (Data is already normalized) ---
        # On utilise df_sync directement car ce sont des Z-scores
        df_returns = df_sync.copy() 

        # --- 3. Check before Manifold ---
        if len(df_returns) < 21:
            logger.error(f"❌ CRITICAL: Not enough common days.")
            return

        
        # --- 2. Manifold Geometry  ---
        dates, matrices = mg.compute_rolling_matrices(df_returns, window=21)
        
        ricci_series = [mg.compute_ricci_matrix_full(m, loadings=df_loadings) for m in matrices]
        ricci_series = np.stack(ricci_series)  # shape 

        # ---Calculer la série de contagion (dérivée seconde) ---
        from contagion import compute_contagion_matrix
        contagion_series = compute_contagion_matrix(ricci_series)
        
        # --- Torsion locale
        torsion_snapshot = np.diag(ricci_series[-1])
        
        # --- Torsion locale
        contagion_snapshot = contagion_series[-1]
        outflow_snapshot = contagion_snapshot.sum(axis=1)


        velocity, _ = mg.compute_manifold_stats(matrices, dates)
        velocity.name = "Manifold_Velocity"
        
        dp_values = sa.compute_papadopoulos_distance(matrices)
        df_dp = pd.Series(dp_values, index=dates, name="Papadopoulos_Dist")
         # ---Distances Dp - The Cones of Evangelos
                
        tss_values = sa.compute_topological_survival_score(matrices)
        df_tss = pd.Series(tss_values, index=dates, name="TSS")

        # --- 3. Indicators ---
        fci_series = ind.compute_flash_condition_index(df_factors)
        fci_series.name = "FCI"
        # --- Compute Spectral Entropy (Diversification Measure) ---
        try:
            entropy_series = sa.compute_multivariate_spectral_entropy(df_factors)
            entropy_series.name = "Entropy"
            logger.info("🧠 Spectral Entropy computed successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to compute Spectral Entropy: {e}", exc_info=True)
            entropy_series = pd.Series(index=df_factors.index, dtype=float, name="Entropy")
       
        # --- 4. Final Data Integration ---
        results = pd.concat([df_dp, df_tss, velocity], axis=1).dropna()
        # Inject PCA latent-state signals
        results["FCI"] = fci_series
        results["Entropy"] = entropy_series
        
        if results.empty:
            logger.error(" ❌ Concatn results fails. Empty DataFrame.")
            return
        logger.info(f"FCI first/last index: {fci_series.index.min()} → {fci_series.index.max()}")
        logger.info(f"Entropy first/last index: {entropy_series.index.min()} → {entropy_series.index.max()}")

        logger.info(f"FCI NaN count: {fci_series.isna().sum()}")
        logger.info(f"Entropy NaN count: {entropy_series.isna().sum()}")

        logger.info(f"Common index length: {len(fci_series.index.intersection(entropy_series.index))}")

        pca_results = pd.concat([fci_series, entropy_series], axis=1).dropna()

        if pca_results.empty:
            logger.error(" ❌ Concat in pca_results fails. Empty DataFrame.")
            return

        # --- 5. Save & Audit ---
        os.makedirs("data/processed", exist_ok=True)
        output_file = "data/processed/mvp2_ricci_results.csv"
        results.to_csv(output_file)
        results.to_csv("data/processed/mvp2_ricci_results.csv")
        pca_results.to_csv("data/processed/mvp2_pca_results.csv")
        
        math_gold = compute_and_save_gold_price(ricci_series, dp_series=dp_values)
        logger.info(f" ✅ Mathematical Gold price is:{math_gold}")
        logger.info(f" ✅ Pipeline Complete. {len(results)} points saved to {output_file}")
        
        # --- 6. Agentic Logic Layer ---
        current_tss = results["TSS"].iloc[-1]
        if current_tss < 50.0:
            logger.warning(f" 🚩 SINGULARITY ALERT: TSS at {current_tss:.2f}% - Strategic Evacuation.")
        elif current_tss < 80.0:
            logger.info(f" ⚠️ TENSION ZONE: TSS at {current_tss:.2f}% - Tactical Hedging.")
        else:
            logger.info(f" 🟢 ISOTROPIC ZONE: System Stable ({current_tss:.2f}%)")

        # --- 7. Automated Visual Reports ---
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            viz.plot_systemic_stress_report(output_file)

            if len(matrices) > 0:
                logger.info("🔍 Computing Micro-Ricci Tomography (All factors, full matrix)...")

                latest_matrix = matrices[-1]

                ricci_pc = mg.compute_ricci_matrix_full(
                    latest_matrix,
                    loadings=df_loadings
                )
                
                distances = compute_dp_per_factor(latest_matrix)

                viz.plot_ricci_tomography_full(
                    ricci_pc,
                    timestamp=datetime.now().strftime("%Y%m%d_%H%M")
                )
                viz.plot_ricci_tomography_top20(
                    ricci_pc,
                    timestamp=datetime.now().strftime("%Y%m%d_%H%M")
                )
                viz.plot_entropy_report(pca_results["Entropy"], save_path="data/processed/entropy_report.png")
                
                fig_cg, ax_cg = viz.plot_contagion_circle(
                    contagion_matrix=contagion_snapshot,
                    twist_values=torsion_snapshot,
                    pc_labels=[f"PC{i+1}" for i in range(len(torsion_snapshot))],
                    title="Contagion Graph – Latest Snapshot"
                )
                fig_cg.savefig(f"data/processed/contagion_circle_graph_{timestamp}.png",
                dpi=300, bbox_inches="tight")
                
                fig_cg, ax_cg = viz.plot_contagion_force(
                contagion_matrix=contagion_snapshot,
                twist_values=torsion_snapshot,
                pc_labels=[f"PC{i+1}" for i in range(len(torsion_snapshot))],
                title="Contagion Force – Latest Snapshot"
                )
                fig_cg.savefig(f"data/processed/contagion_force_graph_{timestamp}.png",
                dpi=300, bbox_inches="tight")

                fig_cone, ax_cone = viz.plot_geometric_cone(
                    Dp=distances,
                    Ricci=np.diag(ricci_pc),
                    pc_labels=[f"PC{i+1}" for i in range(len(distances))],
                    title="The Cone de Evangelos – Latest Snapshot"
                )
                fig_cone.savefig(f"data/processed/geometric_cone_{timestamp}.png",
                 dpi=300, bbox_inches="tight")
                
                # --- Risk Geometry Map (continents × sectors × flows) ---
                try:
                    logger.info("🌍 Generating Global Risk Geometry Map...")

                    fig_risk, ax_risk = plot_risk_geometry_map(
                        contagion_matrix=contagion_snapshot,
                        torsion_values=torsion_snapshot,
                        outflow_values=outflow_snapshot,
                        pc_profile=pc_profile,
                        sector_map=sector_map,
                        continent_map=continent_map,
                        snapshot_date=datetime.now().strftime("%Y-%m-%d"),
                        max_links_per_pc=3

                    )

                    if fig_risk is not None:
                        fig_risk.savefig(
                        f"data/processed/risk_geometry_map_{timestamp}.png",
                        dpi=300,
                        bbox_inches="tight"
                        )
                        logger.info("🌍 Risk Geometry Map saved successfully.")
                    else:
                        logger.error("❌ Risk Geometry Map generation returned None.")

                except Exception as e:
                    logger.error(f"❌ Failed to generate Risk Geometry Map: {e}", exc_info=True)
        except Exception as v_err:
                    logger.error(f" ⚠️ Visualizer failed: {v_err}")

    except Exception as e:
            logger.critical(f" ❌ Pipeline Crash: {e}", exc_info=True)

if __name__ == "__main__":
    # 1. On définit le chemin absolu de manière propre
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    target_file = os.path.join(PROJECT_ROOT, "data", "raw", "paper3_82_normalized.csv")
    
    # 2. On affiche le debug avant de lancer quoi que ce soit
    print(f"DEBUG: Pipeline target -> {target_file}")
    
    # 3. On vérifie l'existence ICI
    if not os.path.exists(target_file):
        print(f"❌ CRITICAL: {target_file} not found even with absolute path.")
    else:
        # 4. On passe explicitement le bon chemin à la fonction
        run_ricci_pipeline(target_file)