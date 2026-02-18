import pandas as pd
import numpy as np
from scipy.linalg import logm, expm
import os
import logging

# --- Logger Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')

class RiemannManifoldAnalyzer:
    def __init__(self, input_file="data/raw/euro_pilot_77.csv"):
        self.input_path = input_file
        self.output_dir = "data/processed"
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def load_and_preprocess(self):
        """Loads CSV and computes log-returns for manifold stability."""
        df = pd.read_csv(self.input_path, index_col=0, parse_dates=True)
        # Log-returns capture the infinitesimal dynamics of the manifold
        returns = np.log(df / df.shift(1)).dropna()
        return returns

    def compute_spd_matrix(self, returns_window, reg=1e-4):
        """
        Computes the Symmetric Positive Definite (SPD) matrix.
        Includes Tikhonov regularization to stabilize the 5050 parameters.
        """
        cov = returns_window.cov().values
        # Regularization ensures the matrix is strictly inside the manifold (invertible)
        cov_stable = cov + reg * np.eye(cov.shape[0])
        return cov_stable

    def rao_fisher_distance(self, P1, P2):
        """
        Calculates the Geodesic Distance between two states of the market.
        This measures the 'structural shock' between two dates.
        """
        # Formula: d = ||log(P1^-1/2 * P2 * P1^-1/2)||F
        P1_inv_sqrt = expm(-0.5 * logm(P1))
        matrix_product = P1_inv_sqrt @ P2 @ P1_inv_sqrt
        distance = np.linalg.norm(logm(matrix_product), ord='fro')
        return distance

    def run_analysis(self, window_size=63):
        """
        Rolling analysis over 779 days to detect crystallization.
        window_size=63 represents a business quarter.
        """
        returns = self.load_and_preprocess()
        n_days = returns.shape[0]
        results = []

        logging.info(f"🚀 Starting Riemann Analysis: {returns.shape[1]} assets | {n_days} days.")

        # Rolling window to compute the trajectory on the manifold
        for i in range(window_size, n_days, 5):  # Step of 5 days for speed
            window = returns.iloc[i-window_size:i]
            
            # 1. Current state on the manifold
            P_current = self.compute_spd_matrix(window)
            
            # 2. Reference state (previous window)
            if i > window_size:
                P_prev = self.compute_spd_matrix(returns.iloc[i-window_size-5:i-5])
                dist = self.rao_fisher_distance(P_prev, P_current)
            else:
                dist = 0

            # 3. Topological Survival Score (TSS)
            # Inverse of the condition number: 1 = healthy, 0 = crystallized/collapsed
            eigvals = np.linalg.eigvalsh(P_current)
            tss = eigvals.min() / eigvals.max()

            results.append({
                'date': returns.index[i],
                'rao_fisher_distance': dist,
                'tss_score': tss
            })

        results_df = pd.DataFrame(results).set_index('date')
        output_file = os.path.join(self.output_dir, "manifold_analytics.csv")
        results_df.to_csv(output_file)
        
        logging.info(f"✅ Analysis Complete. Results saved in {output_path}")
        return results_df

if __name__ == "__main__":
    analyzer = RiemannManifoldAnalyzer()
    analyzer.run_analysis()