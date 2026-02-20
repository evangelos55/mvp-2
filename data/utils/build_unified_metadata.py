import pandas as pd
import json
import logging
import os
import sys

# Configuration du Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("MetadataAuditor")

def build_bulletproof_metadata():
    logger.info("--- [START] UNIFICATION POC1 & POC2 ---")
    
    # --- CONFIGURATION DES CHEMINS ---
    REF_DIR = "data/reference"
    CONFIG_DIR = "config/reporting"
    
    FILES = {
        "geo": os.path.join(REF_DIR, "asset_country_map.csv"),
        "cont": os.path.join(REF_DIR, "continent_map.csv"),
        "labels": os.path.join(CONFIG_DIR, "labels.json")
    }
    
    # 1. Vérification de l'existence des fichiers
    for key, path in FILES.items():
        if not os.path.exists(path):
            logger.error(f"ERREUR : Fichier introuvable -> {path}")
            return False

    try:
        # 2. Chargement des données
        df_geo = pd.read_csv(FILES["geo"])
        df_cont = pd.read_csv(FILES["cont"])
        
        with open(FILES["labels"], 'r') as f:
            labels_cfg = json.load(f)
            
        valid_sectors = list(labels_cfg.get("sectors", {}).keys())
        valid_geo = list(labels_cfg.get("continents", {}).keys())

        # 3. Fusion POC1 (Continent) & POC2 (Country)
        unified = pd.merge(df_geo, df_cont[['Asset', 'Continent']], on='Asset', how='left')
        
        # 4. Normalisation & Harmonisation (Alignement Labels.json)
        for col in ['Asset', 'Country', 'Sector', 'Continent']:
            if col in unified.columns:
                unified[col] = unified[col].astype(str).str.strip()

        mapping_rules = {
            'Private Equity / VC': 'Private Equity',
            'PE_STARTUP_FLOW': 'Private Equity',
            'Real-Estate': 'Real Estate',
            'BANKING_LIQUIDITY': 'EU-Banking',
            'Macro': 'Equity',           # Fallback pour POC1
            'Fixed Income': 'Rates'      # Fallback pour POC1
        }
        unified['Sector'] = unified['Sector'].replace(mapping_rules)
        
        # Remplissage par défaut (Sécurité Graphique)
        unified['Continent'] = unified['Continent'].replace('nan', 'Global').fillna('Global')
        unified['Sector'] = unified['Sector'].replace('nan', 'Unknown').fillna('Unknown')

        # 5. DATA QUALITY AUDIT
        logger.info("--- [DATA QUALITY AUDIT] ---")
        
        # Nettoyage des doublons (ex: RF.PA détecté précédemment)
        if unified.duplicated('Asset').any():
            dupes = unified[unified.duplicated('Asset')]['Asset'].tolist()
            logger.warning(f"⚠️ Nettoyage de {len(dupes)} doublon(s) : {dupes}")
            unified.drop_duplicates('Asset', inplace=True)
            
        # Vérification de l'alignement avec le dictionnaire de couleurs
        mismatched = unified[~unified['Sector'].isin(valid_sectors)]['Sector'].unique()
        if len(mismatched) > 0:
            logger.warning(f"⚠️ Secteurs non définis dans labels.json : {mismatched}")

        # 6. Sauvegarde du fichier maître
        output_path = os.path.join(REF_DIR, "asset_metadata.csv")
        unified.to_csv(output_path, index=False)
        
        logger.info(f"✅ SOURCE DE VÉRITÉ CRÉÉE : {output_path}")
        logger.info(f"📊 Total des actifs réconciliés : {len(unified)}")
        
        return True

    except Exception as e:
        logger.error(f"Échec de l'unification : {e}", exc_info=True)
        return False

if __name__ == "__main__":
    build_bulletproof_metadata()