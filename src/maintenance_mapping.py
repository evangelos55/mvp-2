import json
import pandas as pd
import os

# Chemins
CONFIG_PATH = "config/universes/euro_alternative_100.json"
REF_DIR = "data/reference"
os.makedirs(REF_DIR, exist_ok=True)

def sync_pilot_mappings():
    # 1. Charger la config du pilote
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    
    # 2. Définition des continents par groupe (Logique Métier)
    group_to_continent = {
        "PE_STARTUP_FLOW": "Europe",
        "REAL_ESTATE_GERMANY": "Europe",
        "REAL_ESTATE_FRANCE": "Europe",
        "REAL_ESTATE_SPAIN": "Europe",
        "REAL_ESTATE_PORTUGAL": "Europe",
        "BANKING_LIQUIDITY_SOUTH": "Europe",
        "BANKING_LIQUIDITY_NORTH": "Europe",
        "MACRO_LIQUIDITY_FLOW": "Global",
        "GLOBAL_PROXIES": "Global"
    }

    sector_data = []
    continent_data = []

    # 3. Extraction des tickers
    for group_name, tickers in config.get('tickers', {}).items():
        continent = group_to_continent.get(group_name, "Global")
        # Simplification du nom du secteur pour le rapport
        sector = group_name.split('_')[0].capitalize() 
        if "REAL_ESTATE" in group_name: sector = "Real Estate"
        if "PE_STARTUP" in group_name: sector = "Private Equity"

        for t in tickers:
            sector_data.append({"Asset": t, "Sector": sector})
            continent_data.append({"Asset": t, "Continent": continent})

    # 4. Sauvegarde dans data/reference (Écrase les anciens fichiers MSCI)
    pd.DataFrame(sector_data).to_csv(os.path.join(REF_DIR, "sector_map.csv"), index=False)
    pd.DataFrame(continent_data).to_csv(os.path.join(REF_DIR, "continent_map.csv"), index=False)
    
    print(f"✅ Synchronisation terminée : {len(sector_data)} tickers mappés dans {REF_DIR}")

if __name__ == "__main__":
    sync_pilot_mappings()