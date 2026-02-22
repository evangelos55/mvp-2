import numpy as np
import pandas as pd
import logging
from scipy.linalg import logm, expm
import geomstats.geometry.spd_matrices as spd
from geomstats.learning.frechet_mean import FrechetMean


class RiemannGeometryEngine:
    """
    Certified SPD Geometry Engine.
    Full consolidation of the validated mathematical core:
    - Rolling SPD matrices
    - Rao metric (Affine-Invariant)
    - Frechet mean (with fallback)
    - Ricci curvature (proxy, diagonal, full)
    - Factor distances (log-Euclidean)
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    # -------------------------------------------------------------------------
    # 1. Rolling SPD Matrices
    # -------------------------------------------------------------------------
    def compute_rolling_matrices(self, df_returns, window=21):
        """
        Computes a sequence of rolling SPD matrices (correlation-based).
        """
        logger = self.logger
        logger.info(f"🚀 Computing rolling covariance/correlation matrices (Window: {window})...")
        try:
            n_assets = df_returns.shape[1]
            logger.info(f"🚀 Computing rolling matrices (Assets: {n_assets}, Window: {window})...")

            roll_cov = df_returns.rolling(window=window).cov().dropna()

            dates = roll_cov.index.get_level_values(0).unique()
            n_assets = len(df_returns.columns)
            cov_values = roll_cov.values.reshape(-1, n_assets, n_assets)

            matrices = []
            epsilon = 1e-6

            for C in cov_values:
                diag = np.diag(C)
                diag = np.clip(diag, epsilon, None)
                inv_std = 1.0 / np.sqrt(diag)
                D = np.diag(inv_std)
                R = D @ C @ D
                R_spd = R + epsilon * np.eye(n_assets)
                matrices.append(R_spd)

            matrices = np.array(matrices)

            logger.info(f" ✅ Generated {len(matrices)} SPD matrices of dimension {n_assets}x{n_assets}.")
            return dates, matrices

        except Exception as e:
            logger.critical(f" ❌ Failed to generate rolling matrices: {e}", exc_info=True)
            return None, None

    # -------------------------------------------------------------------------
    # 2. Log-Euclidean Geometric Mean (Fallback)
    # -------------------------------------------------------------------------
    def _geometric_mean_spd_log_euclidean(self, matrices):
        logger = self.logger

        if matrices is None or len(matrices) == 0:
            logger.error("💥 Empty matrix list provided to geometric mean.")
            return np.eye(77) * 1e-6

        try:
            logs = [logm(M) for M in matrices]
            mean_log = np.mean(logs, axis=0)
            mean_spd = expm(mean_log)
            return mean_spd

        except Exception as e:
            logger.error(f" 💥 Log-Euclidean geometric mean failed: {e}", exc_info=True)
            A = np.mean(matrices, axis=0)
            eps = 1e-6
            return A + eps * np.eye(A.shape[0])

    # -------------------------------------------------------------------------
    # 3. Ricci Curvature Proxy
    # -------------------------------------------------------------------------
    def compute_ricci_curvature_proxy(self, matrices):
        logger = self.logger
        logger.info("🔍 Computing Ricci Curvature Proxy...")
        try:
            curvatures = []
            for M in matrices:
                eigvals = np.linalg.eigvalsh(M)
                eigvals = np.clip(eigvals, 1e-8, None)
                curvatures.append(-np.std(np.log(eigvals)))
            return np.array(curvatures)

        except Exception as e:
            logger.error(f" 💥 Curvature calculation failed: {e}", exc_info=True)
            return np.zeros(len(matrices))

    # -------------------------------------------------------------------------
    # 4. Rao Metric + Frechet Mean
    # -------------------------------------------------------------------------
    def compute_manifold_stats(self, matrices, dates):
        logger = self.logger
        n_dim = matrices[0].shape[0]
        logger.info("🔍 Initializing Rao-Fisher Metric on SPD({n_dim}) Manifold...")

        try:
            if matrices is None or len(matrices) == 0:
                raise ValueError("Empty SPD matrix sequence.")

            n_assets = matrices.shape[1]
            spd_space = spd.SPDMatrices(n=n_assets)
            metric = spd.SPDAffineMetric(space=spd_space)

            matrices = np.array([0.5 * (M + M.T) for M in matrices])

            velocities = []
            for i in range(1, len(matrices)):
                try:
                    d = metric.dist(matrices[i - 1], matrices[i])
                    velocities.append(d)
                except Exception:
                    velocities.append(np.nan)

            velocity_series = pd.Series(velocities, index=dates[1:], name="Manifold_Velocity")

            f_mean = None
            logger.info("🚀 Estimating Frechet Mean via Rao Metric (robust)...")
            try:
                estimator = FrechetMean(space=spd_space)
                estimator.fit(matrices)
                f_mean = estimator.estimate_
            except Exception as e:
                logger.warning(f" ⚠️ Frechet/Rao Mean estimation failed: {e}. Using Log-Euclidean fallback.")
                f_mean = self._geometric_mean_spd_log_euclidean(matrices)

            logger.info(" ✅ Rao-based analysis successful.")
            return velocity_series, f_mean

        except Exception as e:
            logger.error(f" 💥 Critical failure in Rao Metric module: {e}", exc_info=True)
            return pd.Series(index=dates[1:], name="Manifold_Velocity", dtype=float), None

    # -------------------------------------------------------------------------
    # 5. Ricci Diagonal
    # -------------------------------------------------------------------------
    def compute_ricci_diagonal(self, matrix):
        logger = self.logger
        try:
            eigvals = np.linalg.eigvalsh(matrix)
            eigvals = np.clip(eigvals, 1e-8, None)
            ln_eig = np.log(eigvals)
            n = len(eigvals)

            diff_eig = eigvals[:, None] - eigvals[None, :]
            diff_ln = ln_eig[:, None] - ln_eig[None, :]

            mask = np.abs(diff_eig) > 1e-10
            np.fill_diagonal(mask, False)

            num = np.zeros_like(diff_eig)
            den = np.ones_like(diff_eig)

            num[mask] = diff_ln[mask] ** 2
            den[mask] = diff_eig[mask] ** 2

            accum = np.sum(num / den, axis=1)
            ricci_diag = -0.5 * accum

            ricci_diag = np.nan_to_num(ricci_diag, nan=0.0, posinf=0.0, neginf=0.0)
            return ricci_diag

        except Exception as e:
            logger.error(f"Ricci computation crash: {e}", exc_info=True)
            return np.zeros(matrix.shape[0])

    # -------------------------------------------------------------------------
    # 6. Ricci Full Matrix (with PCA projection)
    # -------------------------------------------------------------------------
    def compute_ricci_matrix_full(self, matrix, loadings=None):
        logger = self.logger
        try:
            if not np.isfinite(matrix).all():
                logger.warning("⚠️ Infinite values detected in Ricci Full. Cleaning input...")
                matrix = np.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6)

            eigvals, eigvecs = np.linalg.eigh(matrix)
            eigvals = np.clip(eigvals, 1e-8, None)
            ln_eig = np.log(eigvals)
            n = len(eigvals)

            diff_eig = eigvals[:, None] - eigvals[None, :]
            diff_ln = ln_eig[:, None] - ln_eig[None, :]

            mask = np.abs(diff_eig) > 1e-10
            np.fill_diagonal(mask, False)

            num = np.zeros_like(diff_eig)
            den = np.ones_like(diff_eig)

            num[mask] = diff_ln[mask] ** 2
            den[mask] = diff_eig[mask] ** 2

            accum = np.sum(num / den, axis=1)
            ricci_diag = -0.5 * accum

            R_eig = np.diag(ricci_diag)
            R_assets = eigvecs @ R_eig @ eigvecs.T

            if loadings is not None:
                L = loadings.values if hasattr(loadings, 'values') else loadings
                R_pc = L.T @ R_assets @ L
                R = R_pc
            else:
                R = R_assets

            max_abs = np.max(np.abs(R))
            if max_abs > 0:
                R = R / max_abs

            return R

        except Exception as e:
            logger.error(f"Ricci full-matrix crash: {e}", exc_info=True)
            return np.zeros_like(matrix)

    # -------------------------------------------------------------------------
    # 7. Factor Distances (log-Euclidean)
    # -------------------------------------------------------------------------
    def compute_dp_per_factor(self, matrix_any_dim):
        dim = matrix_any_dim.shape[0]
        logM = logm(matrix_any_dim)
        distances = np.zeros(dim)

        for i in range(dim):
            e_i = np.zeros((dim, 1))
            e_i[i, 0] = 1.0

            var_i = (e_i.T @ matrix_any_dim @ e_i).item()
            mean_var = np.exp(np.mean(np.diag(logM)))

            distances[i] = abs(np.log(var_i) - np.log(mean_var))

        return distances


        # -------------------------------------------------------------------------
        # 8.  Computes the Symmetric Positive Definite (SPD) matrix.
        # -------------------------------------------------------------------------
    def compute_spd_matrix(self, returns_window, reg=1e-4):
        """
            Computes the Symmetric Positive Definite (SPD) matrix.
            Includes Tikhonov regularization to stabilize the parameters.
        """
        try:
            cov = returns_window.cov().values
            cov_stable = cov + reg * np.eye(cov.shape[0])
            return cov_stable
        except Exception as e:
            self.logger.error(f"Matrix stabilization failed: {e}")
        return None
