import numpy as np
import pandas as pd
import logging
from scipy.linalg import logm, expm
import geomstats.geometry.spd_matrices as spd
from geomstats.learning.frechet_mean import FrechetMean

import numpy as np
import logging




# --- Setup Logger ---
logger = logging.getLogger(__name__)

def compute_rolling_matrices(df_returns, window=21):
    """ 
    Computes a sequence of rolling  SPD matrices.
    Each matrix represents a state of the market manifold.

    Robust version:
    - Uses rolling covariance
    - Converts to correlation (scale-free, better conditioning)
    - Enforces strict SPD with epsilon on the diagonal

    Returns:
        dates: The time index for the matrices.
        matrices: A 3D numpy array (N_samples, n_assets, n_assets).
    """
    logger.info(f"🚀 Computing rolling covariance/correlation matrices (Window: {window})...")
    try:
        n_assets = df_returns.shape[1]
        logger.info(f"🚀 Computing rolling matrices (Assets: {n_assets}, Window: {window})...")
        # Rolling covariance
        roll_cov = df_returns.rolling(window=window).cov().dropna()

        dates = roll_cov.index.get_level_values(0).unique()
        n_assets = len(df_returns.columns)
        cov_values = roll_cov.values.reshape(-1, n_assets, n_assets)

        matrices = []
        epsilon = 1e-6

        for C in cov_values:
            # Convert covariance to correlation for better conditioning
            diag = np.diag(C)
            diag = np.clip(diag, epsilon, None)
            inv_std = 1.0 / np.sqrt(diag)
            D = np.diag(inv_std)
            R = D @ C @ D

            # Enforce strict SPD
            R_spd = R + epsilon * np.eye(n_assets)
            matrices.append(R_spd)

        matrices = np.array(matrices)

        logger.info(f" ✅ Generated {len(matrices)} SPD matrices of dimension {n_assets}x{n_assets}.")
        return dates, matrices
    except Exception as e:
        logger.critical(f" ❌ Failed to generate rolling matrices: {e}", exc_info=True)
        return None, None

def _geometric_mean_spd_log_euclidean(matrices):
    """
    Log-Euclidean geometric mean of SPD matrices.
    Used as a robust fallback when Frechet/Rao mean fails.
    """
    if matrices is None or len(matrices) == 0:
        logger.error("💥 Empty matrix list provided to geometric mean.")
        return np.eye(77) * 1e-6 # Return a tiny identity matrix instead of crashing
    
    try:
        logs = [logm(M) for M in matrices]
        mean_log = np.mean(logs, axis=0)
        mean_spd = expm(mean_log)
        return mean_spd
    except Exception as e:
        logger.error(f" 💥 Log-Euclidean geometric mean failed: {e}", exc_info=True)
        # Last-resort fallback: arithmetic mean with SPD enforcement
        A = np.mean(matrices, axis=0)
        eps = 1e-6
        return A + eps * np.eye(A.shape[0])

def compute_ricci_curvature_proxy(matrices):
    """
    Calculates a proxy for the Ricci curvature to detect market stress.
    Measures the 'volume distortion' of the N-dimensional correlation space.
    """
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

def compute_manifold_stats(matrices, dates):
    """
    Computes Riemannian velocity and state stability using the Rao (Fisher-Rao) metric.
    Rao Distance is invariant to affine transformations and preserves the SPD manifold structure.

    Robust version:
    - Uses SPDAffineMetric on SPD(n)
    - Frechet Mean with explicit init_point and convergence control
    - Fallback to Log-Euclidean geometric mean if Frechet fails
    """
    n_dim = matrices[0].shape[0]
    logger.info("🔍 Initializing Rao-Fisher Metric on SPD({n_dim}) Manifold...")
    try:
        if matrices is None or len(matrices) == 0:
            raise ValueError("Empty SPD matrix sequence.")

        n_assets = matrices.shape[1]

        # 1. Define the Riemannian manifold space for n x n matrices
        spd_space = spd.SPDMatrices(n=n_assets)

        # 2. Instantiate the Rao metric (Affine-Invariant)
        metric = spd.SPDAffineMetric(space=spd_space)

        # 3. Compute Riemannian Velocity (Rao distance between consecutive states)
        # --- Symmetrize matrices to ensure SPD consistency ---
        matrices = np.array([0.5 * (M + M.T) for M in matrices])

        velocities = []
        for i in range(1, len(matrices)):
            try:
                d = metric.dist(matrices[i - 1], matrices[i])
                velocities.append(d)
            except Exception:
                velocities.append(np.nan)

        velocity_series = pd.Series(velocities, index=dates[1:], name="Manifold_Velocity")

        # 4. Frechet Mean (Geometric/Information Mean) with robust handling
        f_mean = None
        logger.info("🚀 Estimating Frechet Mean via Rao Metric (robust)...")
        try:
            estimator = FrechetMean(space=spd_space)
            estimator.fit(matrices)
            # geomstats uses estimate_ as the attribute for the result
            f_mean = estimator.estimate_
        except Exception as e:
            logger.warning(f" ⚠️ Frechet/Rao Mean estimation failed: {e}. Using Log-Euclidean fallback.")
            f_mean = _geometric_mean_spd_log_euclidean(matrices)

        logger.info(" ✅ Rao-based analysis successful.")
        return velocity_series, f_mean

    except Exception as e:
        logger.error(f" 💥 Critical failure in Rao Metric module: {e}", exc_info=True)
        return pd.Series(index=dates[1:], name="Manifold_Velocity", dtype=float), None

def compute_ricci_diagonal(matrix):
    """
    Direct implementation of Paper #2 (Appendix F)[cite: 56, 1269].
    Quantifies fragility along the 47 latent risk dimensions.

    Robust, vectorized version:
    - Spectral decomposition
    - Handles near-degenerate eigenvalues
    - Ensures Ricci ≤ 0 and finite
    """
    try:
        eigvals = np.linalg.eigvalsh(matrix)
        eigvals = np.clip(eigvals, 1e-8, None)  # Protect against Singularity Wall [cite: 233]
        ln_eig = np.log(eigvals)
        n = len(eigvals)

        # Differences in eigenvalues and log-eigenvalues
        diff_eig = eigvals[:, None] - eigvals[None, :]
        diff_ln = ln_eig[:, None] - ln_eig[None, :]

        # Mask to avoid division by ~0 and self-pairs
        mask = np.abs(diff_eig) > 1e-10
        np.fill_diagonal(mask, False)

        num = np.zeros_like(diff_eig)
        den = np.ones_like(diff_eig)

        num[mask] = diff_ln[mask] ** 2
        den[mask] = diff_eig[mask] ** 2

        accum = np.sum(num / den, axis=1)

        # Ricci curvature is strictly non-positive for SPD(n) [cite: 272, 375]
        ricci_diag = -0.5 * accum

        # Clean numerical artefacts
        ricci_diag = np.nan_to_num(ricci_diag, nan=0.0, posinf=0.0, neginf=0.0)

        return ricci_diag
    except Exception as e:
        logger.error(f"Ricci computation crash: {e}", exc_info=True)
        return np.zeros(matrix.shape[0])

def compute_ricci_matrix_full(matrix, loadings=None):
    """
    Ricci complète sur SPD(n), puis projection éventuelle en base PCA.

    - matrix : SPD (n x n), typiquement corrélation 77x77
    - loadings : matrice de loadings (assets x PC), optionnelle

    Retour :
        Ricci_matrix dans :
        - base 'assets' si loadings is None
        - base 'PC' si loadings est fourni
    """
    try:
        # --- NEW SANITY CHECK ---
        # Replace Infs with a high but finite number or handle as exception
        if not np.isfinite(matrix).all():
            logger.warning("⚠️ Infinite values detected in Ricci Full. Cleaning input...")
            matrix = np.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 1. Spectral decomposition
        eigvals, eigvecs = np.linalg.eigh(matrix)
        eigvals = np.clip(eigvals, 1e-8, None)
        ln_eig = np.log(eigvals)
        n = len(eigvals)

        # 2. Ricci diagonale dans la base propre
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

        # 3. Ricci en base 'assets' : R_assets = Q diag(ricci) Q^T
        R_eig = np.diag(ricci_diag)
        R_assets = eigvecs @ R_eig @ eigvecs.T

        # 4. Projection en base PCA (CORRECTION ALIGNEMENT)
        if loadings is not None:
            # On extrait les valeurs brutes (.values) pour éviter le blocage de Pandas sur les index
            L = loadings.values if hasattr(loadings, 'values') else loadings
            
            # Calcul matriciel pur (L^T @ R_assets @ L)
            R_pc = L.T @ R_assets @ L
            R = R_pc
        else:
            R = R_assets
        
        # 5. Normalisation pour lisibilité (échelle invariante)
        max_abs = np.max(np.abs(R))
        if max_abs > 0:
            R = R / max_abs

        return R

    except Exception as e:
        logger.error(f"Ricci full-matrix crash: {e}", exc_info=True)
        return np.zeros_like(matrix)



def compute_dp_per_factor(matrix_any_dim):
    """
    Compute the geometric distance (log-Euclidean) between each PC direction
    and the barycenter of the SPD(47) matrix.

    Parameters
    ----------
    matrix_any_dim : np.ndarray
        SPD matrix of shape (dim, dim) at time t.

    Returns
    -------
    distances : np.ndarray
        Vector of shape (dim,) where distances[i] = d(PC_i, barycenter).
    """

    # --- 1. Compute barycenter (log-Euclidean mean) ---
    # For a single SPD matrix, the barycenter is simply the matrix itself.
    # But we compute logm once for efficiency.
    
    dim = matrix_any_dim.shape[0]
    logM = logm(matrix_any_dim)

    # --- 2. Distance per factor ---
    distances = np.zeros(dim)

    for i in range(dim):
        # Unit vector for PC_i
        e_i = np.zeros((dim, 1))
        e_i[i, 0] = 1.0

        # Project barycenter onto PC_i direction
        # Equivalent to extracting the variance along PC_i
        var_i = (e_i.T @ matrix_any_dim @ e_i).item()

        # SPD(1) element → log-Euclidean distance
        # d = | log(var_i) - log(mean variance) |
        # mean variance = exp(average diagonal log)
        mean_var = np.exp(np.mean(np.diag(logM)))

        distances[i] = abs(np.log(var_i) - np.log(mean_var))

    return distances


def compute_rao_distance_per_pc(spd_matrix):
    """
    Computes the Riemannian Rao Distance for each Principal Component.
    Measures the geodesic distance on the SPD manifold between the
    Identity matrix and the variance contribution of each PC.
    """
    try:
        dim = spd_matrix.shape[0]
        # Initialize the SPD space and the Affine-Invariant metric (Rao)
        spd_space = spd.SPDMatrices(n=dim)
        metric = spd.SPDAffineMetric(space=spd_space)

        # Reference point: Identity matrix (Barycenter of total diversification)
        identity = np.eye(dim)

        distances = np.zeros(dim)
        epsilon = 1e-6 # Numerical safeguard for SPD manifold boundary

        for i in range(dim):
            # Isolate the contribution of PC_i
            # We build a rank-1 matrix from the variance of the PC
            pc_var = spd_matrix[i, i]
            e_i = np.zeros((dim, 1))
            e_i[i, 0] = 1.0

            # Construct a valid SPD point by adding epsilon to the rank-1 projection
            pc_point = (pc_var * np.outer(e_i, e_i)) + (identity * epsilon)

            # Compute the Geodesic Rao Distance
            distances[i] = metric.dist(identity, pc_point)

        logger.info(f"✅ Rao distances computed for {dim} dimensions.")
        return distances

    except Exception as e:
        logger.error(f"Rao distance calculation failed: {e}")
        return np.zeros(spd_matrix.shape[0])
