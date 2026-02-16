import os
import sys
import numpy as np
import pandas as pd
import pytest

# --- DYNAMIC PATH ADJUSTMENT ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(os.path.join(project_root, 'src'))

import manifold_geometry as mg

# --- FIXTURES ---
@pytest.fixture
def high_dim_data():
    """Generates a 77-series dataset for high-dimensional stress testing."""
    n_assets = 77
    n_days = 150
    np.random.seed(42)
    data = np.random.normal(0, 0.02, (n_days, n_assets))
    df = pd.DataFrame(data, columns=[f"S{i}" for i in range(n_assets)])
    df.index = pd.date_range("2026-01-01", periods=n_days)
    return df

# --- TEST SCENARIOS FOR METHOD 1 ---

def test_rolling_normal_behavior(high_dim_data):
    """Scenario: Normal Behavior - Standard 77-series SPD generation."""
    window = 21
    dates, matrices = mg.compute_rolling_matrices(high_dim_data, window=window)
    
    # Assertions
    assert matrices is not None
    assert matrices.shape[1:] == (77, 77)
    # SPD Property Check (All eigenvalues > 0)
    min_eig = np.linalg.eigvalsh(matrices[-1]).min()
    assert min_eig > 0, f"Matrices must be strictly SPD. Min eigenvalue: {min_eig}"

def test_rolling_abnormal_collinearity(high_dim_data):
    """Scenario: Abnormal Behavior - Forced 100% correlation between assets."""
    df_coll = high_dim_data.copy()
    # Force first 30 assets to be identical (High redundancy)
    for i in range(1, 31):
        df_coll[f"S{i}"] = df_coll["S0"]
    
    _, matrices = mg.compute_rolling_matrices(df_coll, window=21)
    
    # Check if Epsilon-stabilization (1e-6) prevents singularity
    min_eig = np.linalg.eigvalsh(matrices[-1]).min()
    assert min_eig >= 1e-7, "Epsilon stabilization failed to handle collinearity."

def test_rolling_exception_short_data():
    """Scenario: Exception - Dataset shorter than the rolling window."""
    df_short = pd.DataFrame(np.random.rand(10, 77))
    dates, matrices = mg.compute_rolling_matrices(df_short, window=21)
    assert matrices is None or len(matrices) == 0

def test_rolling_unknown_numerical_chaos(high_dim_data):
    """Scenario: Unknown - Numerical 'Infinities' or 'NaNs' in the data feed."""
    df_chaos = high_dim_data.copy()
    df_chaos.iloc[50, 5] = np.inf
    df_chaos.iloc[60, 10] = np.nan
    
    _, matrices = mg.compute_rolling_matrices(df_chaos, window=21)
    
    # Robustness check: Ensure no Infs/NaNs leaked into the manifold
    if matrices is not None:
        assert not np.isnan(matrices).any(), "NaNs detected in SPD matrices."
        assert not np.isinf(matrices).any(), "Infinities detected in SPD matrices."