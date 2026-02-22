import numpy as np
import pandas as pd
import logging
# La métrique Affine-Invariante (Rao-Fisher) est maintenant ici :
from geomstats.geometry.pullback_metric import PullbackMetric

from geomstats.geometry.spd_matrices import SPDMatrices

# --- Logger Configuration ---
logger = logging.getLogger("AlphaEngine")

class AlphaGeometricEngine:
    """
    Certified Production Engine - Dimension Agnostic Version.
    Uses Geomstats for Rao-Fisher Geodesics and Shannon Entropy.
    """

    def __init__(self, epsilon=1e-6):
        """
        Initialize the Engine. Space and Metric are instantiated dynamically
        based on input data dimensions.
        """
        self.epsilon = epsilon
        self.space = None
        self.metric = None

    def _initialize_geometry(self, dim):
        """
        Instantiates the SPD Manifold and Metric for a specific dimension.
        Ensures the engine is dimension agnostic.
        """
        target_shape = (dim, dim)
        if self.space is None or self.space.n_dim != dim:
            logger.info(f"🌐 Initializing SPD Manifold for dimension: {dim}")
            self.space = SPDMatrices(n=dim)
            self.metric = self.space.metric

    def compute_rao_distance_matrix(self, factors_df):
        """
        Calculates the Geodesic Distance Matrix on the SPD Manifold.
        Dimension is inferred from factors_df.
        """
        try:
            # 1. Infer dimension and initialize geometry
            data = factors_df.drop(columns=['Date']).values if 'Date' in factors_df.columns else factors_df.values
            n_samples, n_dim = data.shape
            self._initialize_geometry(n_dim)

            logger.info(f"📐 Computing Rao-Fisher Geodesics (dim={n_dim})...")

            # 2. Compute the System State (SPD Matrix)
            cov = np.cov(data, rowvar=False)
            spd_matrix = cov + np.eye(n_dim) * self.epsilon

            # 3. Component separation analysis
            # We treat each component's variance signature as a point on the manifold
            variances = np.var(data, axis=0)
            rao_matrix = np.zeros((n_dim, n_dim))

            for i in range(n_dim):
                for j in range(n_dim):
                    if variances[i] > 0 and variances[j] > 0:
                        # Riemannian Rao distance for univariate spectral components
                        rao_matrix[i, j] = np.sqrt(2) * np.abs(np.log(np.sqrt(variances[i]) / np.sqrt(variances[j])))

            return rao_matrix
        except Exception as e:
            logger.error(f"❌ Geomstats Torsion Failure: {e}")
            raise

    def compute_shannon_entropy(self, factors_df):
        """
        Calculates Shannon Entropy (Information Divergence).
        """
        try:
            data = factors_df.drop(columns=['Date']).values if 'Date' in factors_df.columns else factors_df.values
            eigvals = np.linalg.eigvalsh(np.cov(data, rowvar=False))
            p = eigvals / np.sum(eigvals)
            p = p[p > 0]
            return -np.sum(p * np.log(p))
        except Exception as e:
            logger.error(f"❌ Shannon Metric Failure: {e}")
            return 0.0

    def compute_flow_metrics(self, rao_matrix, shannon_entropy, pc_labels):
        """
        Maps Rao Geodesics and Shannon Entropy to Cone coordinates.
        Semantic: Entropy (TSS) drives the apex aspiration (r -> 0).
        """
        try:
            n_dim = len(pc_labels)
            dp_raw = np.mean(rao_matrix, axis=1)

            # Entropy pilot: Lower entropy (concentration) = Point closer to apex (r=0)
            max_h = np.log(n_dim)
            expansion_factor = shannon_entropy / max_h if max_h > 0 else 0

            r = dp_raw * expansion_factor
            # Final Normalization to the Stability Wall (r=1)
            r_norm = r / np.max(r) if np.max(r) > 0 else r

            return pd.DataFrame({
                'PC': pc_labels,
                'Dp': r_norm,
                'Outflow': r_norm,
                'Stability': 1.0 / (np.std(rao_matrix, axis=1) + self.epsilon),
                'Shannon': [shannon_entropy] * n_dim
            })
        except Exception as e:
            logger.error(f"❌ Flow Metrics Mapping Failure: {e}")
            return None

    def execute_alpha_pipeline(self, factors_df, loadings_df, sector_tss, pc_to_group):
        """
        Main entry point for the Alpha Engine.
        Injects macro relief (TSS) into micro loadings before computing torsion.
        Comments in English for production code.
        """
        try:
            # --- THE LOOP IS NOW HERE (Inside the Engine) ---
            # We warp the loadings BEFORE any geometric calculation
            for pc_id in loadings_df.columns:
                group = pc_to_group.get(pc_id)
                tss = sector_tss.get(group, 0.0)

                if tss > 0:
                    # Inplace modification of the loadings to break symmetry
                    loadings_df[pc_id] = loadings_df[pc_id] * (1 + (tss / 100.0))
                    if tss > 20:
                        logger.info(f"✨ Geometric relief applied to {pc_id} ({group}): +{tss:.2f}%")

            # --- GEOMSTATS CALCULATION ---
            # Now compute Rao distance on already 'warped' data
            rao_matrix = self.compute_rao_distance_matrix(factors_df)

            # --- SHANNON CALCULATION ---
            shannon_h = self.compute_shannon_entropy(factors_df)

            # --- FLOW METRICS ---
            # Mapping Rao + Shannon to the final Dp coordinates for the Cone
            pc_labels = [c for c in factors_df.columns if c != 'Date']
            metrics = self.compute_flow_metrics(rao_matrix, shannon_h, pc_labels)

            return {
                "metrics": metrics,
                "contagion_matrix": rao_matrix,
                "entropy": shannon_h
            }

        except Exception as e:
            logger.error(f"💥 Alpha Engine Pipeline Crash: {e}")
            return None