import pandas as pd
import numpy as np
import yfinance as yf
import os
import json
import logging
from datetime import datetime
from tqdm import tqdm
from pathlib import Path

# --- Logger Configuration ---
# On utilise une config qui permet d'être surchargée par l'orchestrateur
logger = logging.getLogger(__name__)

def harvest_century_manifold(universe_id="euro_alternative_100", start_date="2023-01-01"):
    """
    Refactored for Project Isolation.
    Maintains the 'Big Three' separation: Raw (Archive) -> Interim (Clean + Archive).
    """
    # 1. PATH RESOLUTION (Audit-Ready)
    # Localisation de la racine du projet mvp-2
    project_root = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

    # Chemins spécifiques aux silos du projet
    json_path = project_root / "config" / "universes" / f"{universe_id}.json"
    raw_dir = project_root / "data" / "raw" / universe_id
    interim_dir = project_root / "data" / "interim" / universe_id

    # Création des répertoires de stockage
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    # 2. LOAD UNIVERSE FROM JSON
    if not json_path.exists():
        logger.error(f"❌ JSON Universe file not found at: {json_path}")
        return

    try:
        with open(json_path, 'r') as f:
            config = json.load(f)

        tickers_dict = config.get("tickers", {})
        all_tickers = list(dict.fromkeys([t for sublist in tickers_dict.values() for t in sublist]))
        logger.info(f"📂 Universe [{universe_id}] loaded: {len(all_tickers)} unique tickers.")
    except Exception as e:
        logger.error(f"❌ Failed to parse JSON: {e}")
        return

    # 3. HARVESTING DATA (Internet -> Memory)
    logger.info(f"🚀 Harvesting {len(all_tickers)} dimensions from Yahoo Finance...")
    data_store = {}
    failed_tickers = []

    for ticker in tqdm(all_tickers, desc="Harvesting Dimensions"):
        try:
            # Utilisation de auto_adjust=True pour la consistance des prix
            df = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)
            if not df.empty:
                series = df['Close']
                # Sécurité si yfinance renvoie un MultiIndex
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                data_store[ticker] = series
            else:
                failed_tickers.append(ticker)
        except Exception:
            failed_tickers.append(ticker)

    # 4. DATA ASSEMBLY
    final_df = pd.DataFrame(data_store)
    if final_df.empty:
        logger.error("❌ CRITICAL: No data recovered from Internet.")
        return

    # 5. ARCHIVING RAW STATE (Immutable Proof)
    # Capture du moment exact de l'extraction
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_file = raw_dir / f"raw_series_{timestamp}.csv"
    final_df.to_csv(raw_file)
    logger.info(f"✅ Raw Data Archived: {raw_file.name}")

    # 6. PROCESSING INTERIM STATE (Normalized for Analytics)
    # Nettoyage de base : Forward & Backward fill pour l'alignement temporel
    interim_df = final_df.ffill().bfill()

    # Définition des chemins Interim
    interim_latest = interim_dir / "series_nettoyees.csv"
    interim_archive = interim_dir / f"series_nettoyees_{timestamp}.csv"

    # Double écriture pour assurer la persistance et l'audit trail
    interim_df.to_csv(interim_latest)
    interim_df.to_csv(interim_archive)

    logger.info(f"✅ Interim Archived: {interim_archive.name}")
    logger.info(f"✅ Interim Reference Updated: {interim_latest.name}")

    # 7. FINAL AUDIT REPORT
    print("\n" + "="*60)
    print(f"📊 DATA FACTORY REPORT - {universe_id.upper()}")
    print("="*60)
    print(f"✅ RAW ARCHIVE      : {raw_file.name}")
    print(f"✅ INTERIM LATEST   : {interim_latest.name}")
    print(f"✅ DIMENSIONS       : {interim_df.shape[1]}")
    print(f"❌ FAILURES         : {len(failed_tickers)}")
    if failed_tickers:
        print(f"   Details: {', '.join(failed_tickers[:5])}...")
    print("="*60 + "\n")

    return interim_latest

if __name__ == "__main__":
    # Test unitaire ou exécution directe
    harvest_century_manifold(universe_id="euro_alternative_100")