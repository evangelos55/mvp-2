import pandas as pd
import numpy as np
import json
import os
import logging
from datetime import datetime

# Configuration du logging professionnel
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

class RegionalRiemannEngine:
    def __init__(self, config_name="euro_alternative_100.json", data_name="euro_pilot_100.csv"):
        # Localisation des dossiers
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_dir = os.path.abspath(os.path.join(self.script_dir, "../../"))
        
        # Chemins mis à jour pour ton nouveau pilot
        self.data_path = os.path.join(self.base_dir, "data", "raw", data_name)
        self.config_path = os.path.join(self.base_dir, "config", "universes", config_name)
        
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file missing at: {self.data_path}")
            
        self.df = pd.read_csv(self.data_path, index_col=0, parse_dates=True)
        
        with open(self.config_path, 'r') as f:
            self.config = json.load(f)
        
        logger.info(f"✅ Riemann Engine Ready. Manifold: {self.df.shape[1]} assets x {self.df.shape[0]} days.")

    def build_spd_matrix(self, data_segment):
        # Returns + Tikhonov Regularization (Fixed at 1e-6 for institutional grade)
        returns = np.log(data_segment / data_segment.shift(1)).dropna()
        cov_matrix = returns.cov().values
        epsilon = 1e-6
        return cov_matrix + np.eye(cov_matrix.shape[0]) * epsilon

    def calculate_geometric_tss(self, spd_matrix):
        # Spectral decomposition
        eigenvalues = np.linalg.eigvalsh(spd_matrix)
        eigenvalues = np.sort(eigenvalues)[::-1]
        
        total_variance = np.sum(eigenvalues)
        if total_variance == 0: return 0.0
        
        # TSS: 1 - (lambda_max / sum_lambdas)
        return float(1.0 - (eigenvalues[0] / total_variance))

    def run_regional_audit(self):
        regional_reports = {}
        logger.info("🛡️ Starting Sectorial Riemann Slicing...")

        for sector_name, ticker_list in self.config['tickers'].items():
            # Match assets present in the current 93-dimension manifold
            active_tickers = [t for t in ticker_list if t in self.df.columns]
            
            if len(active_tickers) < 3:
                continue

            sub_data = self.df[active_tickers]
            spd = self.build_spd_matrix(sub_data)
            tss = self.calculate_geometric_tss(spd)
            
            regional_reports[sector_name] = {
                "tss": tss,
                "assets_count": len(active_tickers),
                "status": "CRITICAL" if tss < 0.15 else "STRESS" if tss < 0.30 else "STABLE"
            }
            
            status_icon = "🔴" if tss < 0.15 else "🟡" if tss < 0.30 else "🟢"
            logger.info(f"{status_icon} {sector_name:25} | TSS: {tss:7.2%} | Assets: {len(active_tickers)}")

        return regional_reports

if __name__ == "__main__":
    try:
        engine = RegionalRiemannEngine()
        results = engine.run_regional_audit()
        
        # Export timestampé pour l'audit
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(engine.base_dir, "data", "reports")
        os.makedirs(output_dir, exist_ok=True)
        
        report_path = os.path.join(output_dir, f"riemann_audit_{timestamp}.json")
        with open(report_path, "w") as f:
            json.dump(results, f, indent=4)
            
        logger.info(f"✅ Production Audit Complete. Archive: {report_path}")
        
    except Exception as e:
        logger.error(f"💥 Critical Failure: {str(e)}")