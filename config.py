# config.py
from datetime import datetime


# 17 Series for Paper 3 Analysis
SERIES_CONFIG = {
    # 11 Sector Proxies (High liquidity, USD, consistent history)
    "MSCI_Energy": "XLE",
    "MSCI_Materials": "XLB",
    "MSCI_Industrials": "XLI",
    "MSCI_Cons_Disc": "XLY",
    "MSCI_Cons_Staples": "XLP",
    "MSCI_Health_Care": "XLV",
    "MSCI_Financials": "XLF",
    "MSCI_Info_Tech": "XLK",
    "MSCI_Comm_Serv": "XLC",
    "MSCI_Utilities": "XLU",
    "MSCI_Real_Estate": "XLRE",
    
    # 6 Macro & Stress Indicators
    "Gold": "GC=F",
    "WTI_Brent": "BZ=F",
    "US_10Y_Yield": "^TNX",
    "Credit_Spread_BB": "HYG",
    "EUR_USD": "EURUSD=X",
    "VIX_Index": "^VIX"
}

SETTINGS = {
    "START_DATE": "2024-01-01",
    "END_DATE": datetime.now().strftime('%Y-%m-%d'), # Dynamique: Aujourd'hui
    "OUTPUT_DIR": "data/raw",
    "THROTTLE_DELAY": 1.2,
    "SAVE_ARCHIVE": True # Option pour garder une trace avant d'écraser
}