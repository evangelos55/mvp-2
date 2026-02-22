import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class RiemannianGeometryEngine:
    """
    Core engine for computing Riemannian flow and contagion forces.
    Processes the PC manifold to extract systemic tension.
    """

    def __init__(self):
        # Small epsilon to ensure SPD (Symmetric Positive Definite) properties
        self.epsilon = 1e-6

    def compute_contagion_matrix(self, factors_table):
        """
        Generates an N x N tension matrix based on the covariance of PC factors.
        Zero-copy friendly: expects a PyArrow table or Pandas DataFrame.
        """
        try:
            # Convert to numpy for matrix operations
            if hasattr(factors_table, 'to_pandas'):
                data = factors_table.to_pandas().iloc[:, 1:].values # Skip Date
            else:
                data = factors_table.iloc[:, 1:].values

            # Compute the precision matrix (Inverse Covariance)
            # In Information Geometry, the Fisher Information Metric is the core.
            cov = np.cov(data, rowvar=False)
            dim = cov.shape[0]

            # Regularization
            spd_matrix = cov + np.eye(dim) * self.epsilon

            # The contagion matrix is defined by the absolute off-diagonal coupling
            # representing the 'tension' between components.
            precision = np.linalg.inv(spd_matrix)
            contagion = np.abs(precision)
            np.fill_diagonal(contagion, 0) # Focus on interactions

            return contagion
        except Exception as e:
            logger.error(f"Failed to compute contagion matrix: {e}")
            raise

    def compute_flow_metrics(self, contagion_matrix):
        """
        Calculates Inflow and Outflow vectors.
        Outflow = Potential to perturb the system (Epicenter)
        Inflow = Vulnerability to external shocks (Contagion)
        """
        # Outflow: Sum of rows (force exerted)
        outflow = np.sum(contagion_matrix, axis=1)

        # Inflow: Sum of columns (stress received)
        inflow = np.sum(contagion_matrix, axis=0)

        return {
            "outflow": outflow,
            "inflow": inflow
        }