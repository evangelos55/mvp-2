import numpy as np
import pandas as pd
import logging

from src.analysis.riemann_engine import RiemannGeometryEngine  # ton moteur certifié

logger = logging.getLogger("AlphaEngine")


class AlphaGeometricEngine:
    """
    Alpha Engine 2.0
    - Wrapper géométrique autour de RiemannGeometryEngine (SPD certifié)
    - Produit les métriques nécessaires aux figures Phase 3 :
        * metrics (Dp, Stability, Outflow, Shannon)
        * contagion_matrix (Rao distances)
        * entropy (Shannon)
    """

    def __init__(self, epsilon=1e-6, window=63, step=5):
        self.epsilon = epsilon
        self.window = window
        self.step = step
        self.geom_engine = RiemannGeometryEngine()

    # ---------------------- UTILITAIRES DE BASE ----------------------

    def _compute_shannon_entropy(self, data_matrix):
        """
        Shannon Entropy sur le spectre de la covariance.
        """
        try:
            cov = np.cov(data_matrix, rowvar=False)
            eigvals = np.linalg.eigvalsh(cov)
            eigvals = eigvals[eigvals > 0]
            p = eigvals / np.sum(eigvals)
            return float(-np.sum(p * np.log(p)))
        except Exception as e:
            logger.error(f"❌ Shannon Metric Failure: {e}")
            return 0.0

    def _compute_rao_distance_matrix_from_spd(self, spd_matrices):
        """
        Construit une matrice de distances géodésiques Rao entre états successifs
        à partir d'une trajectoire SPD(t).
        """
        try:
            dates = np.arange(len(spd_matrices))
            velocity_series, _ = self.geom_engine.compute_manifold_stats(spd_matrices, dates)

            # On transforme la série de vitesses en matrice de "contagion"
            # Simplement : distance cumulée entre états (approximation géodésique)
            v = velocity_series.values
            n = len(v) + 1
            dist_matrix = np.zeros((n, n))

            # Distance cumulée le long de la trajectoire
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

    # ---------------------- PIPELINE PRINCIPAL ----------------------

    def execute_alpha_pipeline(self, factors_df, loadings_df, sector_tss, pc_to_group):
        """
        Alpha Engine 2.0 :
        - Warp des loadings par TSS (comme avant)
        - Construction d'une trajectoire SPD sur les facteurs
        - Extraction :
            * Entropie de Shannon
            * Matrice de distances géodésiques (contagion_matrix)
            * Dp / Stability / Outflow à partir de la géométrie SPD
        """
        try:
            # 1. Extraction des données numériques
            if 'Date' in factors_df.columns:
                data = factors_df.drop(columns=['Date']).values
                pc_labels = [c for c in factors_df.columns if c != 'Date']
            else:
                data = factors_df.values
                pc_labels = list(factors_df.columns)

            # --- FIX SHANNON: always enforce 2D numeric matrix ---
            data = np.asarray(data, dtype=float)

            # Si data est 1D → reshape en colonne
            if data.ndim == 1:
                data = data.reshape(-1, 1)

    # 2. Warp des loadings par TSS (logique existante conservée)
            for pc_id in loadings_df.columns:
                group = pc_to_group.get(pc_id)
                tss = sector_tss.get(group, 0.0)
                if tss > 0:
                    loadings_df[pc_id] = loadings_df[pc_id] * (1 + (tss / 100.0))
                    if tss > 20:
                        logger.info(f"✨ Geometric relief applied to {pc_id} ({group}): +{tss:.2f}%")

            # 3. Construction d'une trajectoire SPD(t) sur les facteurs
            # On travaille ici dans l'espace des PC (déjà orthogonaux)
            df_factors_numeric = pd.DataFrame(data, columns=pc_labels)
            dates_idx = np.arange(len(df_factors_numeric))
            _, spd_matrices = self.geom_engine.compute_rolling_matrices(
                df_returns=df_factors_numeric,
                window=self.window
            )
            if spd_matrices is None or len(spd_matrices) == 0:
                raise ValueError("SPD trajectory could not be constructed from factors.")

            # 4. Entropie de Shannon (globale)
            shannon_h = self._compute_shannon_entropy(data)

            # 5. Matrice de distances géodésiques (contagion_matrix)
            contagion_matrix = self._compute_rao_distance_matrix_from_spd(spd_matrices)
            if contagion_matrix is None:
                raise ValueError("Contagion matrix could not be computed.")

            # 6. Ricci + Dp par facteur sur la moyenne SPD
            # On prend la moyenne géométrique (Frechet ou fallback) sur la trajectoire
            _, f_mean = self.geom_engine.compute_manifold_stats(spd_matrices, dates_idx[:len(spd_matrices)])
            if f_mean is None:
                raise ValueError("Frechet mean could not be computed.")

            # Dp par facteur (log-euclidien sur SPD(n))
            dp_vec = self.geom_engine.compute_dp_per_factor(f_mean)

            # Ricci diagonale (fragilité directionnelle)
            ricci_diag = self.geom_engine.compute_ricci_diagonal(f_mean)

            # 7. Mapping vers les métriques pour le cône
            # - Dp : distance géométrique par facteur (normalisée)
            # - Stability : -Ricci (plus Ricci est négatif, plus c'est fragile)
            # - Outflow : on peut réutiliser Dp comme intensité de flux
            dp_norm = dp_vec / np.max(dp_vec) if np.max(dp_vec) > 0 else dp_vec
            stability_raw = -ricci_diag  # plus c'est grand, plus c'est stable
            stability_norm = stability_raw / np.max(stability_raw) if np.max(stability_raw) > 0 else stability_raw

            metrics = pd.DataFrame({
                "PC": pc_labels[:len(dp_norm)],
                "Dp": dp_norm,
                "Outflow": dp_norm,
                "Stability": stability_norm,
                "Shannon": [shannon_h] * len(dp_norm)
            })

            return {
                "metrics": metrics,
                "contagion_matrix": contagion_matrix,
                "entropy": shannon_h
            }

        except Exception as e:
            logger.error(f"💥 Alpha Engine 2.0 Pipeline Crash: {e}", exc_info=True)
            return None

    class AlphaGeometricEngine:
        ...

    def compute_shannon_entropy(self, factors_df):
        if 'Date' in factors_df.columns:
            data = factors_df.drop(columns=['Date']).values
        else:
            data = factors_df.values
        return self._compute_shannon_entropy(data)
