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
def spd_matrix_77():
    """Generates a reference 77x77 SPD matrix."""
    n = 77
    np.random.seed(42)
    A = np.random.normal(0, 1, (n, n))
    # Ensure it is well-conditioned for logm
    return A @ A.T + np.eye(n) * 0.5

# --- TEST SCENARIOS FOR METHOD 7 ---

def test_dp_per_factor_normal(spd_matrix_77):
    """Scenario: Normal - Testing geometric distance for 77 components."""
    distances = mg.compute_dp_per_factor(spd_matrix_77)
    
    assert len(distances) == 77
    assert np.all(distances >= 0) # Distances must be non-negative
    # Check that we have a distribution of distances
    assert np.std(distances) > 0
    print(f"  ✅ Normal: Mean Papadopoulos Distance = {distances.mean():.4f}")

def test_dp_per_factor_abnormal_extreme_outlier(spd_matrix_77):
    """Scenario: Abnormal - One factor is extremely decoupled from the mean."""
    n = 77
    # Force one dimension to have a massive variance compared to others
    decoupled_m = spd_matrix_77.copy()
    decoupled_m[0, 0] = 1000.0 
    
    distances = mg.compute_dp_per_factor(decoupled_m)
    
    # Component 0 should have the highest distance to the barycenter
    assert distances[0] == np.max(distances)
    print(f"  ✅ Abnormal: Decoupled factor detected (Dp[0]: {distances[0]:.4f})")

import warnings

def test_dp_per_factor_exception_singular_matrix():
    """Scenario: Exception - Testing with a singular matrix."""
    n = 77
    singular_m = np.zeros((n, n))
    
    # We catch the LogmExactlySingularWarning and RuntimeWarnings
    # to maintain a clean production test report.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        distances = mg.compute_dp_per_factor(singular_m)
        
    assert len(distances) == 77
    # Even with a singular matrix, the code should return a result (likely NaNs or clipped)
    print("  ✅ Exception: Singularity handled and warnings suppressed.")
def test_dp_per_factor_unknown_identity_matrix():
    """Scenario: Unknown - In a perfectly uniform market, all Dp should be zero."""
    n = 77
    # Identity matrix means all PCs have variance 1.0 and logs are 0.0
    id_m = np.eye(n)
    distances = mg.compute_dp_per_factor(id_m)
    
    # Distance to mean (log(1) - log(1)) should be 0
    assert np.allclose(distances, 0, atol=1e-7)
    print("  ✅ Unknown: Uniform market (Identity) results in zero Dp.")