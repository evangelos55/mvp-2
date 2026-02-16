import os
import sys
import numpy as np
import pandas as pd
import pytest

# --- PATH ADJUSTMENT ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(os.path.join(project_root, 'src'))

import manifold_geometry as mg

@pytest.fixture
def test_setup():
    """Generates a 77x77 SPD matrix and mock PCA loadings."""
    n = 77
    np.random.seed(42)
    A = np.random.normal(0, 1, (n, n))
    matrix = A @ A.T + np.eye(n)
    
    # Loadings: 77 assets x 77 PCs (Identity for simple projection test)
    loadings = pd.DataFrame(np.eye(n), 
                            index=[f"Asset_{i}" for i in range(n)], 
                            columns=[f"PC{i}" for i in range(n)])
    return matrix, loadings

# --- TEST SCENARIOS FOR METHOD 6 ---

def test_ricci_full_normal_projection(test_setup):
    """Scenario: Normal - Standard full Ricci matrix projection."""
    matrix, loadings = test_setup
    
    # Compute Ricci matrix projected on PC space
    r_matrix = mg.compute_ricci_matrix_full(matrix, loadings=loadings)
    
    assert r_matrix.shape == (77, 77)
    # Result should be normalized (max abs value = 1.0)
    assert np.isclose(np.max(np.abs(r_matrix)), 1.0)
    print(f"  ✅ Normal: Full Ricci Matrix (77x77) projected and normalized.")

def test_ricci_full_no_loadings(test_setup):
    """Scenario: Abnormal - Compute Ricci in Asset space (no loadings)."""
    matrix, _ = test_setup
    r_matrix = mg.compute_ricci_matrix_full(matrix, loadings=None)
    
    assert r_matrix.shape == (77, 77)
    # Check symmetry of the Ricci tensor in asset space
    assert np.allclose(r_matrix, r_matrix.T, atol=1e-8)
    print("  ✅ Abnormal: Ricci tensor computed in raw asset space.")

def test_ricci_full_exception_dim_mismatch(test_setup):
    """Scenario: Exception - Loadings dimensions don't match matrix."""
    matrix, _ = test_setup
    wrong_loadings = pd.DataFrame(np.random.rand(10, 10)) # 10x10 instead of 77x77
    
    # Should be caught by the try/except in manifold_geometry.py
    r_matrix = mg.compute_ricci_matrix_full(matrix, loadings=wrong_loadings)
    assert r_matrix.shape == (77, 77)
    assert np.all(r_matrix == 0)
    print("  ✅ Exception: Dimension mismatch handled (Zero matrix returned).")

def test_ricci_full_unknown_infinite_values(test_setup):
    """Scenario: Unknown - Handling of Infinite inputs in the matrix."""
    _, loadings = test_setup
    inf_matrix = np.full((77, 77), np.inf)
    
    r_matrix = mg.compute_ricci_matrix_full(inf_matrix, loadings=loadings)
    assert not np.isnan(r_matrix).any()
    print("  ✅ Unknown: Infinite matrix handled via spectral clipping.")