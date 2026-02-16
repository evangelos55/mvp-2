import os
import sys
import numpy as np
import pandas as pd
import pytest
from datetime import datetime

# --- DYNAMIC PATH ADJUSTMENT ---
current_dir = os.path.dirname(os.path.abspath(__file__)) # folder 'tests'
project_root = os.path.dirname(current_dir)             # folder 'mvp-2'
src_path = os.path.join(project_root, 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

# --- Import Module Under Test ---
try:
    import manifold_geometry as mg
    print("✅ Module 'manifold_geometry' loaded successfully.")
except ImportError as e:
    print(f"❌ critical: Could not find src/manifold_geometry.py. Error: {e}")
    sys.exit(1)

# =================================================================
# TEST SUITE: compute_rolling_matrices (77 Dimensions)
# =================================================================

def test_compute_rolling_matrices():
    """
    Test suite for rolling SPD matrices extraction.
    Scenarios: Normal, Abnormal (Collinearity), Exception (Short data), Unknown (NaNs).
    """
    n_assets = 77
    window = 21
    dates = pd.date_range("2026-01-01", periods=100)

    # --- SCENARIO 1: NORMAL BEHAVIOR ---
    print("\nRunning Scenario: Normal Behavior...")
    df_normal = pd.DataFrame(np.random.normal(0, 0.01, (100, n_assets)), 
                             index=dates, columns=[f"S{i}" for i in range(n_assets)])
    
    d, m = mg.compute_rolling_matrices(df_normal, window=window)
    
    assert m is not None and len(m) > 0
    assert m.shape[1:] == (n_assets, n_assets)
    # Check if strictly SPD
    assert np.all(np.linalg.eigvalsh(m[-1]) > 0), "Matrices must be strictly SPD."
    print("  ✅ Normal Scenario: PASSED")

    # --- SCENARIO 2: ABNORMAL (COLLINEARITY) ---
    print("Running Scenario: Abnormal (Collinearity)...")
    df_coll = df_normal.copy()
    df_coll.iloc[:, 1:10] = df_coll.iloc[:, 0:1] # Force rank deficiency
    
    _, m_coll = mg.compute_rolling_matrices(df_coll, window=window)
    # Epsilon must have saved the matrix from singularity
    assert np.all(np.linalg.eigvalsh(m_coll[-1]) > 0)
    print("  ✅ Abnormal Scenario: PASSED (Epsilon stabilized)")

    # --- SCENARIO 3: EXCEPTION (SHORT DATA) ---
    print("Running Scenario: Exception (Insufficient data)...")
    df_short = df_normal.iloc[:10] # 10 < window(21)
    d_exc, m_exc = mg.compute_rolling_matrices(df_short, window=window)
    assert m_exc is None or len(m_exc) == 0
    print("  ✅ Exception Scenario: PASSED")

    # --- SCENARIO 4: UNKNOWN (SINGULARITY/NaNs) ---
    print("Running Scenario: Unknown (Numerical Noise)...")
    df_noise = df_normal.copy()
    df_noise.iloc[50, 5] = np.nan
    df_noise.iloc[51, 10] = np.inf
    
    _, m_noise = mg.compute_rolling_matrices(df_noise, window=window)
    if m_noise is not None:
        assert not np.isnan(m_noise).any()
        assert not np.isinf(m_noise).any()
    print("  ✅ Unknown Scenario: PASSED (Robustness verified)")

if __name__ == "__main__":
    test_compute_rolling_matrices()