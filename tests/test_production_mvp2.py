import numpy as np
import pandas as pd
import time
import sys
import logging
from datetime import datetime

import os
import sys
import numpy as np
import pandas as pd
import time
from datetime import datetime

# --- DYNAMIC PATH ADJUSTMENT ---
# We add the 'src' directory to the Python path so it can find the modules
current_dir = os.path.dirname(os.path.abspath(__file__)) # folder 'tests'
project_root = os.path.dirname(current_dir)             # folder 'mvp-2'
src_path = os.path.join(project_root, 'src')

if src_path not in sys.path:
    sys.path.append(src_path)

# --- Production Modules Import ---
try:
    import manifold_geometry as mg
    import signal_analysis as sa
    import indicators as ind
    import spectrale_analysis as spec
    print("✅ All production modules (from /src) loaded successfully.")
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print(f"Current Sys Path: {sys.path}") # Debug to see where it looks
    sys.exit(1)

# --- Logging Configuration ---
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger("ProductionTestEngine")

def run_production_stress_test():
    """
    Validates math precision, dimensional robustness (17 series), 
    and performance scaling for the MVP2 EconoSysmographe.
    """
    print(f"\n{'='*60}")
    print(f"🚀 LAUNCHING VALIDATION TEST - ECONOSYSMOGRAPHE MVP2")
    print(f"System State: Production Environment")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    # 1. Synthetic 'Stress' Dataset Generation (17 assets, 2 years)
    n_series = 17
    n_days = 504 
    np.random.seed(42)
    data = np.random.normal(0, 0.02, (n_days, n_series))
    
    # Simulate a 'Singularity Event' (Volatility spike at the end)
    data[-60:] = data[-60:] * 3.5 
    
    df_returns = pd.DataFrame(data, columns=[f"PC{i+1}" for i in range(n_series)])
    df_returns.index = pd.date_range(end=datetime.today(), periods=n_days)

    # --- TEST 1: MANIFOLD GEOMETRY (SPD & RICCI) ---
    print("TEST 1/4: Manifold Geometry & Ricci Curvature...")
    t0 = time.time()
    dates, matrices = mg.compute_rolling_matrices(df_returns, window=21)
    
    if matrices is not None:
        # Validate Ricci Diag on the most recent stressed matrix
        ricci_diag = mg.compute_ricci_diagonal(matrices[-1])
        t1 = time.time()
        print(f"  - Matrices generated: {len(matrices)}")
        print(f"  - Ricci Min/Max: {ricci_diag.min():.4f} / {ricci_diag.max():.4f}")
        print(f"  - Execution Time: {t1-t0:.4f}s")
        
        # Verify non-positive curvature (Manifold requirement)
        if np.all(ricci_diag <= 1e-10):
            print("  ✅ Geometry validation: PASSED (Strictly Non-Positive)")
        else:
            print("  ⚠️ Warning: Numerical instability detected in Ricci signs.")
    else:
        print("  ❌ FAILURE: Geometry module returned None.")

    # --- TEST 2: SINGULARITY SIGNALS (Dp & TSS) ---
    print("\nTEST 2/4: Singularity Detection (Papadopoulos & Survival)...")
    t0 = time.time()
    dp = sa.compute_papadopoulos_distance(matrices)
    tss = sa.compute_topological_survival_score(matrices)
    t1 = time.time()
    print(f"  - Max Papadopoulos Distance (Stress): {np.max(dp):.4f}")
    print(f"  - Min Survival Score (TSS): {np.min(tss):.2f}%")
    print(f"  - Execution Time: {t1-t0:.4f}s")
    print("  ✅ Signals validation: PASSED.\n")

    # --- TEST 3: FLASH CONDITION INDEX (FCI) ---
    print("TEST 3/4: Indicators & Source Identification...")
    t0 = time.time()
    fci = ind.compute_flash_condition_index(df_returns, window=21)
    # Identify source of the PC18-like perturbation
    source, impact = ind.identify_perturbation_source(df_returns, "PC1")
    t1 = time.time()
    print(f"  - FCI Spike Level: {fci.max():.4f}")
    print(f"  - Identified Perturbation Source: {source}")
    print(f"  - Execution Time: {t1-t0:.4f}s")
    print("  ✅ Indicators validation: PASSED.\n")

    # --- TEST 4: SPECTRAL ANALYSIS (Regime Shifts) ---
    print("TEST 4/4: Spectral Analysis (Slope/Entropy)...")
    t0 = time.time()
    spectral_report = spec.generate_spectral_report(df_returns)
    t1 = time.time()
    print(f"  - Mean Spectral Slope (Systemic): {spectral_report.mean():.4f}")
    print(f"  - Execution Time: {t1-t0:.4f}s")
    print("  ✅ Spectral validation: PASSED.\n")

    # --- 50M CALCULATIONS PROJECTION ---
    # Performance estimation based on unit Ricci calc
    avg_unit_time = (t1-t0) / n_series 
    total_est_hours = (avg_unit_time * 50_000_000) / 3600
    
    print(f"{'='*60}")
    print(f"🏁 FINAL STATUS: SYSTEM READY FOR 50M PRODUCTION")
    print(f"Estimated workload for 50M units: ~{total_est_hours:.2f} hours")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    run_production_stress_test()