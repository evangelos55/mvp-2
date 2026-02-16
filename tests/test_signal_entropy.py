import os
import sys
import numpy as np
import pytest

# --- DYNAMIC PATH ADJUSTMENT ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(os.path.join(project_root, 'src'))

import signal_analysis as sa

# --- FIXTURES ---
@pytest.fixture
def spd_matrices():
    """Generates 10 SPD matrices (77x77) for Entropy testing."""
    n = 77
    np.random.seed(42)
    # Identity-like matrices have maximum entropy (perfect disorder/independence)
    return np.array([np.eye(n) + np.random.normal(0, 0.01, (n, n)) for _ in range(10)])

# --- TEST SCENARIOS FOR ENTROPY ---

def test_entropy_normal_complexity(spd_matrices):
    """Scenario: Normal - High structural complexity."""
    entropy_values = sa.compute_rolling_entropy(spd_matrices)
    
    assert len(entropy_values) == 10
    # Entropy for 77 dimensions should be positive and high
    assert np.all(entropy_values > 0)
    print(f"  ✅ Normal: Average Entropy = {entropy_values.mean():.4f}")

def test_entropy_abnormal_crystallization():
    """Scenario: Abnormal - Market crystallization (All assets correlated)."""
    n = 77
    # A matrix where all assets are 99% correlated (Rank 1 approximation)
    correlated_m = np.full((n, n), 0.99)
    np.fill_diagonal(correlated_m, 1.0)
    
    entropy_values = sa.compute_rolling_entropy(np.array([correlated_m]))
    
    # Entropy should be significantly lower than in the normal case
    assert entropy_values[0] < 2.0 
    print(f"  ✅ Abnormal: Crystallization detected (Entropy: {entropy_values[0]:.4f})")

def test_entropy_exception_nan_inputs():
    """Scenario: Exception - NaNs in the SPD matrices."""
    n = 77
    bad_m = np.full((n, n), np.nan)
    
    # Should be caught by the internal try/except in signal_analysis.py
    entropy_values = sa.compute_rolling_entropy(np.array([bad_m]))
    
    assert len(entropy_values) == 1
    assert entropy_values[0] == 0 or np.isnan(entropy_values[0])
    print("  ✅ Exception: NaNs handled.")

def test_entropy_unknown_scaling():
    """Scenario: Unknown - Entropy should be invariant to global scaling."""
    n = 77
    m1 = np.eye(n)
    m2 = np.eye(n) * 10.0 # Scale doesn't change the correlation structure
    
    e1 = sa.compute_rolling_entropy(np.array([m1]))
    e2 = sa.compute_rolling_entropy(np.array([m2]))
    
    # The spectral entropy (based on normalized eigenvalues) should be identical
    assert np.isclose(e1[0], e2[0], atol=1e-5)
    print("  ✅ Unknown: Scale invariance confirmed.")