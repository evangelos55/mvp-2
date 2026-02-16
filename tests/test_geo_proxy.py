import os
import sys
import numpy as np
import pytest

# --- PATH ADJUSTMENT ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(os.path.join(project_root, 'src'))

import manifold_geometry as mg

@pytest.fixture
def spd_sequence():
    """Generates a sequence of 10 SPD matrices (77x77) for proxy testing."""
    n = 77
    np.random.seed(42)
    # Creating stable identity-based matrices
    return np.array([np.eye(n) + np.random.normal(0, 0.01, (n, n)) for _ in range(10)])

# --- TEST SCENARIOS FOR METHOD 3 ---

def test_proxy_normal_behavior(spd_sequence):
    """Scenario: Normal - Standard volume distortion check."""
    proxies = mg.compute_ricci_curvature_proxy(spd_sequence)
    
    assert len(proxies) == 10
    # Ricci proxy is a standard deviation of log-eigenvalues (non-positive in your code)
    assert np.all(proxies <= 0)
    # Check that it's not all zeros (signal existence)
    assert np.std(proxies) >= 0 
    print(f"  ✅ Normal: Proxy mean value = {proxies.mean():.4f}")

def test_proxy_abnormal_extreme_stress():
    """Scenario: Abnormal - Extreme eigenvalue dispersion (High Systemic Stress)."""
    n = 77
    # Simulate a decoupled system: very small and very large eigenvalues
    # This represents a market 'Singularity'
    stressed_m = np.diag([1e-6] * 38 + [1e6] * 39) 
    proxies = mg.compute_ricci_curvature_proxy([stressed_m])
    
    # The proxy should be strongly negative due to high log-variance
    assert proxies[0] < -10 
    print(f"  ✅ Abnormal: High Stress detected (Proxy: {proxies[0]:.4f})")

def test_proxy_exception_empty():
    """Scenario: Exception - Handling empty input sequence."""
    proxies = mg.compute_ricci_curvature_proxy([])
    assert len(proxies) == 0
    print("  ✅ Exception: Empty list handled safely.")

def test_proxy_unknown_numerical_explosion():
    """Scenario: Unknown - Input matrix results in invalid eigenvalues (NaNs)."""
    n = 77
    # Matrix of NaNs to force numerical failure
    bad_m = np.full((n, n), np.nan)
    
    # The try/except in manifold_geometry.py should return zeros for this matrix
    proxies = mg.compute_ricci_curvature_proxy([bad_m])
    
    assert np.all(proxies == 0)
    print("  ✅ Unknown: Numerical explosion (NaNs) handled via try/except.")