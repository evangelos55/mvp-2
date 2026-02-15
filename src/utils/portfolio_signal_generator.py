import pandas as pd
import numpy as np
import logging
import os
import sys
from datetime import datetime

# --- 1. Path Configuration (Independent Execution) ---
# This ensures the script can find 'config' and 'src' even when run from /utils
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

# Import Project Config
try:
    from config import SETTINGS
except ImportError:
    # Fallback if config is missing during standalone tests
    SETTINGS = {"TOTAL_DIMENSIONS": 44}

# --- 2. Professional Logging with Glyphs ---
class GlyphFormatter(logging.Formatter):
    FORMATS = {
        logging.INFO: "🔹 [SIGNAL] %(message)s",
        logging.WARNING: "🟠 [HEDGE] %(message)s",
        logging.ERROR: "❌ [FAIL] %(message)s",
        logging.CRITICAL: "🚨 [CRASH] %(message)s"
    }
    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno, "%(message)s")
        return logging.Formatter(log_fmt, datefmt="%H:%M:%S").format(record)

logger = logging.getLogger("SignalGenerator")
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(GlyphFormatter())
    logger.addHandler(ch)

class PortfolioSignalGenerator:
    """
    Independent Trading Unit for MVP2.
    Processes Risk Manifold data to produce multi-portfolio instructions.
    """
    def __init__(self, risk_data_path=None, gold_data_path=None, capital=1000000):
        # Default paths relative to Project Root
        self.risk_path = risk_data_path or os.path.join(BASE_DIR, "data/processed/mvp2_ricci_results.csv")
        self.gold_path = gold_data_path or os.path.join(BASE_DIR, "data/processed/gold_price.csv")
        self.total_capital = capital
        self.sp500_target = 0.80 * self.total_capital
        
        
    def calculate_signals(self, mkt_gold_price=5000.0):
        """
        Processes manifold geometry into trading orders with 'Minsky Moment' safeguards.
        Uses Glyph logging for high-visibility terminal diagnostics.
        """
        logger.info(f"⚙️ Accessing Risk Data at: {self.risk_path}")
        
        try:
            # --- 1. Data Ingestion & Integrity Check ---
            if not os.path.exists(self.risk_path):
                raise FileNotFoundError(f"Risk data not found at {self.risk_path}")
            
            risk_df = pd.read_csv(self.risk_path, index_col=0, parse_dates=True)
            gold_df = pd.read_csv(self.gold_path)
            
            if risk_df.empty or gold_df.empty:
                raise ValueError("Source data files are empty. Cannot generate signal.")
            
            latest = risk_df.iloc[-1]
            math_gold = gold_df["Gold_Math"].iloc[0]
            
            # --- 2. Strategic Metric Extraction ---
            tss = latest["TSS"]          # Topological Survival Score (System Oxygen)
            fci = latest["FCI"]          # Flash Condition Index (Stress Concentration)
            gold_gap = (mkt_gold_price - math_gold) / math_gold # Value Decoupling
            
            logger.info(f"📊 Analysis Parameters: TSS={tss:.2f}% | Gold Gap={gold_gap:.1%}")

            # --- 3. Decision Logic (Traffic Light System) ---
            # Green: High stability, low stress
            if tss > 80.0 and gold_gap < 0.15 and fci < 0.60:
                signal, exposure = "GREEN", 1.0
                logger.info("🟢 SIGNAL: System Isotropic. Maintaining full exposure.")

            # Orange: Structural tension, partial de-risking
            elif 50.0 <= tss <= 80.0 or 0.15 <= gold_gap <= 0.25:
                signal, exposure = "ORANGE", 0.5
                logger.warning("🟠 SIGNAL: Structural tension detected. Hedging 50%.")

            # Red: Singularity wall or Minsky Moment signature
            else:
                signal, exposure = "RED", 0.0
                logger.critical(f"🚨 SIGNAL: MINSKY MOMENT RISK (TSS {tss:.2f}%). EMERGENCY EXIT.")

            # --- 4. Signal Persistence (Preventing Regression) ---
            res = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "signal": signal,
                "exposure_eur": self.sp500_target * exposure,
                "tss": tss,
                "fci": fci,
                "gold_gap": gold_gap,
                "math_gold": math_gold
            }

            # Save the specific geometric state to history
            history_file = os.path.join(os.path.dirname(self.risk_path), "geometric_signals_history.csv")
            df_hist = pd.DataFrame([res])
            
            if not os.path.isfile(history_file):
                df_hist.to_csv(history_file, index=False)
            else:
                df_hist.to_csv(history_file, mode='a', header=False, index=False)
            
            logger.info(f"💾 Geometry signals archived to {history_file}")

            return res

        except Exception as e:
            # --- 5. Fail-Safe / Emergency Handler ---
            logger.error(f"💥 Calculation Error: {e}")
            logger.critical("🚨 PIPELINE FAILURE: Defaulting to 100% CASH for capital protection.")
            return {
                "signal": "RED",
                "exposure_eur": 0.0,
                "tss": 0.0,
                "gold_gap": 0.0
            }

                     
    def main(self):
        """Main execution sequence for standalone deployment."""
        logger.info(f"🚀 Signal Engine Active - Target Capital: {self.total_capital:,.2f} EUR")
        
        results = self.calculate_signals()
        
        if results is None:
            logger.critical("🚨 EMERGENCY: Signal generation failed. Recommendation: 100% CASH.")
            sys.exit(1)

        # Terminal Report (Institutional Style)
        print("\n" + "═"*60)
        print(f"  PORTFOLIO SIGNAL REPORT | {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("═"*60)
        
        status_glyph = {"GREEN": "🟢", "ORANGE": "🟠", "RED": "🔴"}[results['signal']]
        
        print(f"  SYSTEM STATUS: {status_glyph} {results['signal']}")
        print(f"  METRICS:       TSS: {results['tss']:.2f}% | Gold Gap: {results['gold_gap']:.1%}")
        print(f"  S&P 500 POS:   {results['exposure_eur']:,.2f} EUR")
        print("═"*60 + "\n")

if __name__ == "__main__":
    # Create and run the generator
    generator = PortfolioSignalGenerator()
    generator.main()