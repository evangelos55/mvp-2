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
def target_matrix():
    """Generates a standard 77x77 SPD correlation matrix."""
    n = 77
    np.random.seed(42)
    A = np.random.normal(0, 1, (n, n))
    # Ensure SPD property
    return A @ A.T + np.eye(n)

# --- TEST SCENARIOS FOR METHOD 5 ---

def test_ricci_diag_normal(target_matrix):
    """Scenario: Normal - Testing curvature on 77 dimensions."""
    ricci = mg.compute_ricci_diagonal(target_matrix)
    
    assert len(ricci) == 77
    # Theoretical constraint: Ricci curvature on SPD(n) is strictly non-positive
    assert np.all(ricci <= 1e-10) 
    assert not np.isnan(ricci).any()
    print(f"  ✅ Normal: Ricci Fragility Mean = {ricci.mean():.4f}")

def test_ricci_diag_abnormal_high_stress():
    """Scenario: Abnormal - Testing extreme fragility (Singularity Wall)."""
    n = 77
    # Simulate a market singularity: one dimension is collapsing (near-zero eigenvalue)
    stressed_m = np.eye(n)
    stressed_m[0, 0] = 1e-7 # The 'Wall'
    
    ricci = mg.compute_ricci_diagonal(stressed_m)
    
    # The collapsed dimension must show significantly higher fragility (more negative)
    assert ricci[0] < ricci[1]
    print(f"  ✅ Abnormal: High stress detected on Component 0 (Ricci: {ricci[0]:.2f})")

def test_ricci_diag_exception_wrong_dim():
    """Scenario: Exception - Passing a non-square matrix."""
    wrong_m = np.zeros((10, 5))
    # Should be caught by the try/except in manifold_geometry.py
    ricci = mg.compute_ricci_diagonal(wrong_m)
    assert len(ricci) == 10 # Returns zeros of the first dimension size
    assert np.all(ricci == 0)
    print("  ✅ Exception: Non-square matrix handled.")

def test_ricci_diag_unknown_all_zero():
    """Scenario: Unknown - Testing total singularity (void matrix)."""
    n = 77
    void_m = np.zeros((n, n))
    # The np.clip(eigvals, 1e-8, None) in your code must prevent log(0)
    ricci = mg.compute_ricci_diagonal(void_m)
    assert len(ricci) == 77
    assert not np.isinf(ricci).any()
    print("  ✅ Unknown: Total singularity wall handled via clipping.")