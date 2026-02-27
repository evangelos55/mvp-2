import numpy as np
import pandas as pd
import logging

from src.analysis.riemann_engine import RiemannGeometryEngine

logger = logging.getLogger("AlphaEngine")

class AlphaGeometricEngine:
    """
    Alpha Engine 2.0 — Extended Institutional Version.
    - Preserves all legacy temporal geometry functions.
    - Adds Cross-Sectional Contagion for Paper 3 Sector Mapping.
    """

    def __init__(self, epsilon=1e-6, window=63, step=5):
        self.epsilon = epsilon
        self.window = window
        self.step = step
        self.geom_engine = RiemannGeometryEngine()

    # ---------------------- UTILS: ENTROPY ----------------------

    def _compute_shannon_entropy(self, data_matrix):
        """Standard Shannon Entropy on covariance spectrum."""
        try:
            cov = np.cov(data_matrix, rowvar=False)
            eigvals = np.linalg.eigvalsh(cov)
            eigvals = eigvals[eigvals > 0]
            p = eigvals / np.sum(eigvals)
            return float(-np.sum(p * np.log(p)))
        except Exception as e:
            logger.error(f"❌ Shannon Metric Failure: {e}")
            return 0.0

    # ---------------------- [NEW] SECTORIAL CONTAGION ----------------------

    def _compute_cross_sectional_contagion(self, f_mean):
        """
        Calculates the interaction between PCs (93x93) for Figure 2.
        Uses the Frechet Mean to extract geometric correlation.
        """
        try:
            # 1. Convert SPD Covariance to Geometric Correlation
            d = np.sqrt(np.diag(f_mean))
            contagion_mat = f_mean / np.outer(d, d)

            # 2. Cleanup: Remove diagonal and take absolute values
            np.fill_diagonal(contagion_mat, 0)
            contagion_mat = np.abs(contagion_mat)

            # 3. Scaling for visualization thresholding in risk_map.py
            if contagion_mat.max() > 0:
                contagion_mat = contagion_mat / contagion_mat.max()

            return contagion_mat
        except Exception as e:
            logger.error(f"❌ Cross-sectional Contagion Engine Failure: {e}")
            return None

    # ---------------------- [LEGACY] TEMPORAL DISTANCE ----------------------

    def _compute_rao_distance_matrix_from_spd(self, spd_matrices):
        """
        LEGACY: Measures cumulative geodesic distance over time.
        Produces an NxN matrix (N = time steps). DO NOT DELETE.
        """
        try:
            dates = np.arange(len(spd_matrices))
            velocity_series, _ = self.geom_engine.compute_manifold_stats(spd_matrices, dates)
            v = velocity_series.values
            n = len(v) + 1
            dist_matrix = np.zeros((n, n))
            cumulative = np.zeros(n)
            for i in range(1, n):
                cumulative[i] = cumulative[i-1] + (v[i-1] if not np.isnan(v[i-1]) else 0.0)
            for i in range(n):
                for j in range(n):
                    dist_matrix[i, j] = abs(cumulative[i] - cumulative[j])
            return dist_matrix
        except Exception as e:
            logger.error(f"❌ Rao Distance Matrix Failure: {e}")
            return None

    # ---------------------- MAIN ALPHA PIPELINE ----------------------

    def execute_alpha_pipeline(self, factors_df, loadings_df, sector_tss, pc_to_group):
        """
        Orchestrates the geometric analysis for Paper 3.
        - Warp loadings.
        - Build SPD Trajectory.
        - Compute Cross-sectional Contagion for Figure 2.
        """
        try:
            # 1. Data Cleaning & Labeling
            if 'Date' in factors_df.columns:
                data = factors_df.drop(columns=['Date']).values
                pc_labels = [c for c in factors_df.columns if c != 'Date']
            else:
                data = factors_df.values
                pc_labels = list(factors_df.columns)

            data = np.asarray(data, dtype=float)

            # 2. Loading Warp (TSS Geometric Relief)
            for pc_id in loadings_df.columns:
                group = pc_to_group.get(pc_id)
                tss = sector_tss.get(group, 0.0)
                if tss > 0:
                    loadings_df[pc_id] = loadings_df[pc_id] * (1 + (tss / 100.0))

            # 3. SPD Trajectory & Stats
            df_factors_numeric = pd.DataFrame(data, columns=pc_labels)
            dates_idx = np.arange(len(df_factors_numeric))
            _, spd_matrices = self.geom_engine.compute_rolling_matrices(df_factors_numeric, window=self.window)

            # Important: Get the Frechet Mean for current snapshot
            _, f_mean = self.geom_engine.compute_manifold_stats(spd_matrices, dates_idx[:len(spd_matrices)])

            # 4. CONTAGION SELECTION (Figure 2 Fix)
            # We keep the legacy one in the code for future use
            temporal_dist = self._compute_rao_distance_matrix_from_spd(spd_matrices)

            # We use the new one for the Sector Risk Map
            contagion_matrix = self._compute_cross_sectional_contagion(f_mean)

            # 5. Core Geometric Metrics
            dp_vec = self.geom_engine.compute_dp_per_factor(f_mean)
            ricci_diag = self.geom_engine.compute_ricci_diagonal(f_mean)

            # 6. Final Results Compilation
            # Outflow is now systemic export intensity.
            outflow_vec = np.sum(contagion_matrix, axis=1)

            metrics = pd.DataFrame({
                "PC": pc_labels[:len(dp_vec)],
                "Dp": dp_vec / np.max(dp_vec) if np.max(dp_vec) > 0 else dp_vec, # Distance Géodésique
                "Tr": -ricci_diag / np.max(np.abs(ricci_diag)) if np.max(np.abs(ricci_diag)) > 0 else -ricci_diag, # ALIAS: Torsion de Ricci
                "Stability": -ricci_diag / np.max(np.abs(ricci_diag)) if np.max(np.abs(ricci_diag)) > 0 else -ricci_diag, # Dette Technique
                "Outflow": outflow_vec / np.max(outflow_vec) if np.max(outflow_vec) > 0 else outflow_vec,
                "Shannon": [self._compute_shannon_entropy(data)] * len(dp_vec)
            })
            return {
                "metrics": metrics,
                "contagion_matrix": contagion_matrix, # 93x93 matrix for arrows
                "temporal_contagion": temporal_dist,   # Legacy support
                "entropy": self._compute_shannon_entropy(data)
            }

        except Exception as e:
            logger.error(f"💥 Alpha Engine Pipeline Failure: {e}", exc_info=True)
            return None

    def compute_shannon_entropy(self, factors_df):
        """Helper for external calls."""
        data = factors_df.drop(columns=['Date']).values if 'Date' in factors_df.columns else factors_df.values
        return self._compute_shannon_entropy(data)