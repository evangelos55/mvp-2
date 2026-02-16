import os
import sys
import numpy as np
import pandas as pd
import pytest
import warnings

# --- PATH ADJUSTMENT ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(os.path.join(project_root, 'src'))

import manifold_geometry as mg

@pytest.fixture
def spd_stream():
    """Generates a stream of 20 SPD matrices (77x77) and corresponding dates."""
    n = 77
    n_samples = 20
    np.random.seed(42)
    # Generate random matrices and force SPD
    matrices = np.array([np.eye(n) + np.random.normal(0, 0.01, (n, n)) for _ in range(n_samples)])
    dates = pd.date_range("2026-01-01", periods=n_samples)
    return matrices, dates

# --- TEST SCENARIOS FOR METHOD 4 ---

def test_stats_normal_velocity(spd_stream):
    """Scenario: Normal - Standard Riemannian velocity and stability mean."""
    matrices, dates = spd_stream
    velocity_series, f_mean = mg.compute_manifold_stats(matrices, dates)
    
    assert len(velocity_series) == len(dates) - 1
    assert f_mean is not None
    assert f_mean.shape == (77, 77)
    assert np.all(np.linalg.eigvalsh(f_mean) > 0)
    print(f"  ✅ Normal: Manifold Velocity Mean = {velocity_series.mean():.4f}")

def test_stats_abnormal_static_market(spd_stream):
    """Scenario: Abnormal - Velocity must be near zero for identical matrices."""
    matrices, dates = spd_stream
    static_matrices = np.array([matrices[0] for _ in range(len(matrices))])
    
    velocity_series, _ = mg.compute_manifold_stats(static_matrices, dates)
    
    # On extrait les .values pour la comparaison NumPy
    assert np.allclose(velocity_series.values, 0, atol=1e-4)
    print(f"  ✅ Abnormal: Static market velocity confirmed near zero.")

def test_stats_exception_empty_input():
    """Scenario: Exception - Handling empty list or single matrix."""
    dates = pd.date_range("2026-01-01", periods=1)
    matrix = np.array([np.eye(77)])
    
    velocity_series, f_mean = mg.compute_manifold_stats(matrix, dates)
    
    assert len(velocity_series) == 0
    print("  ✅ Exception: Insufficient data for velocity handled.")

def test_stats_unknown_metric_failure(spd_stream):
    """Scenario: Unknown - Metric failure handling (Singular matrices)."""
    matrices, dates = spd_stream
    matrices[5] = np.zeros((77, 77)) # Inject total singularity
    
    # CORRECTION: Catch and ignore warnings to keep the console clean 
    # during known stress tests that trigger singularity alerts.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        velocity_series, f_mean = mg.compute_manifold_stats(matrices, dates)
    
    # Check that at least one NaN is present at index 5 (where singularity was injected)
    assert velocity_series.isna().any()
    print("  ✅ Unknown: Metric failure handled (NaN injected).")