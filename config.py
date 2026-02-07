# config.py - Version étendue (UK & Mexique inclus)
from datetime import datetime

SERIES_CONFIG = {
    # 11 Sector Proxies (Base Paper 3)
    "MSCI_Energy": "XLE", "MSCI_Materials": "XLB", "MSCI_Industrials": "XLI",
    "MSCI_Cons_Disc": "XLY", "MSCI_Cons_Staples": "XLP", "MSCI_Health_Care": "XLV",
    "MSCI_Financials": "XLF", "MSCI_Info_Tech": "XLK", "MSCI_Comm_Serv": "XLC",
    "MSCI_Utilities": "XLU", "MSCI_Real_Estate": "XLRE",
    
    # 6 Macro & Stress Indicators
    "Gold": "GC=F", "WTI_Brent": "BZ=F", "US_10Y_Yield": "^TNX",
    "Credit_Spread_BB": "HYG", "EUR_USD": "EURUSD=X", "VIX_Index": "^VIX",

    # --- PAYS & REGIONS (10 au total maintenant) ---
    "MSCI_China": "MCHI", "MSCI_Europe_EZ": "EZU", "MSCI_Australia": "EWA",
    "MSCI_Brazil": "EWZ", "MSCI_Japan": "EWJ", "MSCI_Canada": "EWC",
    "MSCI_India": "EPI", "MSCI_SouthAfrica": "EZA",
    "MSCI_UK": "EWU",       # NOUVEAU: Royaume-Uni
    "MSCI_Mexico": "EWW",   # NOUVEAU: Mexique

    # --- CURRENCIES ---
    "USD_CNY": "CNY=X", "USD_JPY": "JPY=X", "USD_AUD": "AUDUSD=X",
    "USD_CAD": "CAD=X", "USD_BRL": "BRL=X", "USD_INR": "INR=X",
    "USD_GBP": "GBPUSD=X", # NOUVEAU: Livre Sterling
    "USD_MXN": "MXN=X",    # NOUVEAU: Peso Mexicain
    
    "Carbon_Price": "KRBN"
}

MACRO_CONFIG = {
    "CPI_USA": "CPIAUCSL",         # Version désaisonnalisée (plus stable)
    "CPI_Australia": "FPCPITOTLZGAUS", # Alternative pour l'Australie
    "CPI_China": "CHNCPIALLMINMEI",
    "CPI_Eurozone": "CP0000EZ19M086NEST",
    "CPI_UK": "GBRCPIALLMINMEI",
    "CPI_MX": "MEXCPIALLMINMEI",
    "CPI_JP": "CPALTT01JPM657N",
    "CPI_IN": "CPALTT01INM657N",
    "CPI_BR": "CPALTT01BRM657N",
    "CPI_CA": "CPALTT01CAM657N",
    "CPI_ZA": "ZAFCPIALLMINMEI"
}

SETTINGS = {
    "START_DATE": "2024-01-01",
    "END_DATE": datetime.now().strftime('%Y-%m-%d'),
    "OUTPUT_DIR": "data/raw",
    "THROTTLE_DELAY": 1.2,
    "SAVE_ARCHIVE": True,
    "FRED_API_KEY": "2ebe3c89d03f82ce5ecc8b776ba93480",
    "TOTAL_DIMENSIONS": 44
    }