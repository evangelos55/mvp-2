import pandas as pd
import numpy as np
from scipy.linalg import logm, expm
import logging

# --- Logger Configuration ---
logger = logging.getLogger("RiemannEngine")

class RiemannManifoldAnalyzer:
    def __init__(self):
        """
        Certified Riemann Engine (Production Version).
        Mathematical core for Manifold Geometry, Curvature and Geodesic Distances.
        """
        pass

    def compute_spd_matrix(self, returns_window, reg=1e-4):
        """
        Computes the Symmetric Positive Definite (SPD) matrix.
        Includes Tikhonov regularization to stabilize the parameters.
        """
        try:
            cov = returns_window.cov().values
            # Regularization ensures the matrix is strictly inside the manifold (invertible)
            cov_stable = cov + reg * np.eye(cov.shape[0])
            return cov_stable
        except Exception as e:
            logger.error(f"Matrix stabilization failed: {e}")
            return None

    def rao_fisher_distance(self, P1, P2):
        """
        Calculates the Geodesic Distance between two states of the market.
        Measures the 'structural shock' or velocity on the manifold.
        """
        try:
            # Formula: d = ||log(P1^-1/2 * P2 * P1^-1/2)||F
            # Use of eigendecomposition for more stability than logm/expm on large matrices
            vals1, vecs1 = np.linalg.eigh(P1)
            P1_inv_sqrt = vecs1 @ np.diag(1.0 / np.sqrt(vals1)) @ vecs1.T

            matrix_product = P1_inv_sqrt @ P2 @ P1_inv_sqrt

            # Distance calculated via eigenvalues of the product (more robust)
            vals_prod = np.linalg.eigvalsh(matrix_product)
            distance = np.sqrt(np.sum(np.log(np.maximum(vals_prod, 1e-9))**2))

            return float(distance)
        except Exception as e:
            logger.warning(f"Geodesic distance calculation failed: {e}")
            return 0.0

    def calculate_rolling_metrics(self, returns, window_size=63, step=5):
        """
        Processes a segment of returns to extract trajectory metrics.
        Returns a dictionary of metrics for the Geometry Atlas.
        """
        n_days = returns.shape[0]
        if n_days < window_size:
            return None

        results = []

        # Iteration to compute trajectory
        for i in range(window_size, n_days, step):
            window = returns.iloc[i-window_size:i]
            P_current = self.compute_spd_matrix(window)

            if P_current is None: continue

            # 1. Geodesic Velocity
            dist = 0.0
            if i > window_size:
                P_prev = self.compute_spd_matrix(returns.iloc[i-window_size-step:i-step])
                if P_prev is not None:
                    dist = self.rao_fisher_distance(P_prev, P_current)

            # 2. Topological Survival Score (TSS)
            eigvals = np.linalg.eigvalsh(P_current)
            tss = float(eigvals.min() / eigvals.max()) if eigvals.max() > 0 else 0.0

            results.append({
                'rao_fisher_distance': dist,
                'tss_score': tss
            })

        if not results: return None

        # Aggregation for the current slice
        df_res = pd.DataFrame(results)
        return {
            "mean_tss": df_res['tss_score'].mean(),
            "last_tss": df_res['tss_score'].iloc[-1],
            "max_velocity": df_res['rao_fisher_distance'].max(),
            "mean_velocity": df_res['rao_fisher_distance'].mean()
        }

if __name__ == "__main__":
    # Test unitaire avec data factice
    engine = RiemannManifoldAnalyzer()
    dummy_data = pd.DataFrame(np.random.randn(100, 5))
    print(engine.calculate_rolling_metrics(dummy_data, window_size=20))