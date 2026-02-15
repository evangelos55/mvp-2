import os
import sys
import pandas as pd
import requests
import logging
import io
from datetime import datetime
from tqdm import tqdm

# Configuration du chemin pour importer config.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from config import MACRO_CONFIG, SETTINGS
    
    if not os.path.exists("logs"): 
        os.makedirs("logs")
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[logging.FileHandler("logs/macro_extraction.log"), logging.StreamHandler()]
    )
    logger = logging.getLogger("macro_extraction")
    API_KEY = SETTINGS.get("FRED_API_KEY")
except ImportError:
    print("❌ Error: config.py not found or log directory inaccessible.")
    exit()

def fetch_fred_api(series_id, api_key):
    """Récupère les données via l'API JSON officielle de la FRED avec gestion d'erreurs."""
    url = f"https://api.stlouisfed.org/fred/series/observations?series_id={series_id}&api_key={api_key}&file_type=json"
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status() # Lève une exception pour les codes 4xx et 5xx
        
        data = response.json().get('observations', [])
        if not data:
            logger.warning(f"Empty data received for series {series_id}")
            return None
            
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df.set_index('date', inplace=True)
        return df['value']
        
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP Error for {series_id}: {e.response.status_code}")
    except Exception as e:
        logger.error(f"💥 Critical error fetching {series_id}: {str(e)}")
    return None

def main():
    # --- Configuration des Chemins de Production ---
    raw_dir = SETTINGS.get("OUTPUT_DIR", "data/raw")
    input_filename = "paper3_36_series_clean.csv" # Ta matrice Yahoo 36 colonnes
    output_filename = "paper3_47_series_final.csv" # Matrice Master finale
    
    input_path = os.path.join(raw_dir, input_filename)
    output_path = os.path.join(raw_dir, output_filename)

    if not API_KEY:
        logger.error("💀 FRED_API_KEY is missing in config.py. Aborting.")
        return

    logger.info(f"🚀 Starting Production Macro Extraction (API Key: {API_KEY[:5]}***)")

    # 1. Chargement de la matrice de base
    try:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found at {input_path}")
        df_base = pd.read_csv(input_path, index_col=0, parse_dates=True)
        logger.info(f"✅ Base matrix loaded: {df_base.shape[1]} series found.")
    except Exception as e:
        logger.critical(f"💀 Failed to load base matrix: {e}")
        return

    # 2. Collecte des données d'inflation
    macro_data = {}
    for name, ticker in tqdm(MACRO_CONFIG.items(), desc="📥 Fetching Inflation"):
        series = fetch_fred_api(ticker, API_KEY)
        if series is not None:
            macro_data[name] = series
        else:
            logger.warning(f"⚠️ Skipping {name} due to fetch failure.")

    # 3. Fusion, Synchronisation et Nettoyage
    if macro_data:
        try:
            df_macro = pd.DataFrame(macro_data)
            
            # Jointure avec la matrice Daily
            final_df = df_base.join(df_macro, how='left')
            
            # Forward Fill : Indispensable pour la synchro Daily/Monthly
            final_df.ffill(inplace=True)
            
            # Nettoyage : On ne drop que les lignes où les données de bourse sont absentes
            # On tolère quelques colonnes macro vides si le fetch a échoué
            final_df.dropna(subset=list(df_base.columns), inplace=True)
            
            # Sauvegarde
            final_df.to_csv(output_path)
            
            logger.info(f"✨ Master Matrix Ready: {output_path}")
            logger.info(f"📊 Final Dimensions: {final_df.shape[0]} Rows x {final_df.shape[1]} Columns")
            
            if final_df.shape[1] < 41: # Alerte si on perd trop de colonnes
                logger.warning(f"🚩 Coverage Alert: Only {final_df.shape[1]} columns synchronized.")
                
        except Exception as e:
            logger.error(f"💥 Failed to merge or save data: {e}")
    else:
        logger.error("❌ No macro data collected. Master matrix was not updated.")

if __name__ == "__main__":
    main()