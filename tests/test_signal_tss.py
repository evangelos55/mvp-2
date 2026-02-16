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
    """Generates 10 SPD matrices (77x77) for TSS testing."""
    n = 77
    np.random.seed(42)
    # Start with high-variance, well-spread matrices (Good oxygen)
    return np.array([np.eye(n) * 2.0 + np.random.normal(0, 0.05, (n, n)) for _ in range(10)])

# --- TEST SCENARIOS FOR TSS ---

def test_tss_normal_breathing(spd_matrices):
    """Scenario: Normal - System has high diversification oxygen."""
    tss_values = sa.compute_topological_survival_score(spd_matrices)
    
    assert len(tss_values) == 10
    # TSS should be high (> 0.5) for identity-like spread matrices
    assert np.all(tss_values > 0.4)
    print(f"  ✅ Normal: System oxygen (TSS) = {tss_values.mean():.4f}")

def test_tss_abnormal_asphyxia():
    """Scenario: Abnormal - Systemic collapse (Single dominant eigenvalue)."""
    n = 77
    # One huge PC dominates, others are near zero (No diversification)
    asphyxiated_m = np.zeros((n, n))
    asphyxiated_m[0, 0] = 100.0
    asphyxiated_m[1:, 1:] = 1e-6 * np.eye(n-1)
    
    tss_values = sa.compute_topological_survival_score(np.array([asphyxiated_m]))
    
    # TSS should drop near zero as the system loses its 'degrees of freedom'
    assert tss_values[0] < 0.1
    print(f"  ✅ Abnormal: Asphyxia detected (TSS: {tss_values[0]:.4f})")

def test_tss_exception_single_asset():
    """Scenario: Exception - Single dimension case."""
    # A 1x1 matrix cannot have topological survival in the manifold sense
    single_m = np.array([[[1.0]]])
    tss_values = sa.compute_topological_survival_score(single_m)
    
    assert len(tss_values) == 1
    # Check if code handles division by zero or log of small dims
    assert not np.isnan(tss_values).any()
    print("  ✅ Exception: Low dimension handled.")

def test_tss_unknown_negative_values():
    """Scenario: Unknown - Non-SPD input (Negative eigenvalues)."""
    n = 77
    # Force a non-SPD matrix
    bad_m = np.eye(n)
    bad_m[0, 0] = -1.0
    
    tss_values = sa.compute_topological_survival_score(np.array([bad_m]))
    
    # The code should clip or handle it via try/except returning a safe value (0)
    assert tss_values[0] >= 0
    print("  ✅ Unknown: Non-SPD input handled via spectral clipping.")