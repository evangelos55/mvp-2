import numpy as np
import logging

logger = logging.getLogger(__name__)


def compute_contagion_matrix(ricci_series: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """
    Compute the contagion matrix from a time series of Ricci curvature matrices using second-order differences.

    Parameters
    ----------
    ricci_series : np.ndarray
        A 3D array of shape (T, N, N), where T is the number of time steps and N is the number of latent factors.
        Each slice ricci_series[t] should be a symmetric matrix representing Ricci curvature at time t.
    threshold : float, optional
        Minimum value to retain in the contagion matrix. Values below this threshold are set to zero.

    Returns
    -------
    np.ndarray
        A 3D array of shape (T-2, N, N) representing the contagion matrices over time.
        contagion[t] corresponds to time t+1 (i.e., centered second derivative at t+1).
    """
    try:
        if ricci_series.ndim != 3:
            raise ValueError("Input must be a 3D array of shape (T, N, N).")

        T, N, M = ricci_series.shape
        if N != M:
            raise ValueError("Each Ricci matrix must be square (N x N).")

        if T < 3:
            raise ValueError("At least 3 time steps are required to compute second-order differences.")

        logger.info(f"Computing contagion matrix from Ricci series with shape {ricci_series.shape}...")

        contagion = np.zeros((T - 2, N, N))

        for t in range(1, T - 1):
            second_derivative = ricci_series[t + 1] - 2 * ricci_series[t] + ricci_series[t - 1]
            contagion[t - 1] = np.maximum(0, -second_derivative)

        if threshold > 0:
            contagion[contagion < threshold] = 0

        logger.info("Contagion matrix computation completed successfully.")
        return contagion

    except Exception as e:
        logger.error(f"Error computing contagion matrix: {e}")
        raise