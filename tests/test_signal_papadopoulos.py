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
    """Generates 10 SPD matrices (77x77) to simulate a market path."""
    n = 77
    np.random.seed(42)
    return np.array([np.eye(n) + np.random.normal(0, 0.01, (n, n)) for _ in range(10)])

# --- TEST SCENARIOS FOR PAPADOPOULOS ---

def test_papadopoulos_normal(spd_matrices):
    """Scenario: Normal - Standard Dp calculation for 77 dimensions."""
    dp_values = sa.compute_papadopoulos_distance(spd_matrices)
    
    assert len(dp_values) == 10
    assert np.all(dp_values >= 0)
    print(f"  ✅ Normal: Max Dp = {np.max(dp_values):.4f}")

def test_papadopoulos_abnormal_stress():
    """Scenario: Abnormal - Extreme matrix deformation (Stress event)."""
    n = 77
    # Create a near-singular matrix to simulate a 'Singularity'
    stress_matrix = np.eye(n) * 1e-6
    matrices = np.array([stress_matrix])
    
    dp_values = sa.compute_papadopoulos_distance(matrices)
    
    # Dp should be very high when the matrix is near the 'Singularity Wall'
    assert dp_values[0] > 10.0
    print(f"  ✅ Abnormal: High tension detected (Dp: {dp_values[0]:.2f})")

def test_papadopoulos_exception_empty():
    """Scenario: Exception - Empty input list."""
    dp_values = sa.compute_papadopoulos_distance([])
    assert len(dp_values) == 0
    print("  ✅ Exception: Empty list handled.")

def test_papadopoulos_unknown_identity():
    """Scenario: Unknown - Perfect equilibrium (Identity matrix)."""
    n = 77
    id_matrices = np.array([np.eye(n) for _ in range(5)])
    dp_values = sa.compute_papadopoulos_distance(id_matrices)
    
    # In perfect equilibrium, Dp should be effectively 0
    assert np.allclose(dp_values, 0, atol=1e-7)
    print("  ✅ Unknown: Identity equilibrium results in zero distance.")