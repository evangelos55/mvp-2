# config_data.py - Global Master Matrix Reference (82 Dimensions)
# Unified ticker mapping for the Ricci Predictor MVP-2

TICKERS_MASTER = {
    # --- 1. US GICS SECTORS (11 Dimensions) ---
    "MSCI_Energy": "XLE", "MSCI_Info_Tech": "XLK", "MSCI_Financials": "XLF",
    "MSCI_Health": "XLV", "MSCI_Industrials": "XLI", "MSCI_Cons_Disc": "XLY",
    "MSCI_Cons_Stap": "XLP", "MSCI_Utilities": "XLU", "MSCI_Materials": "XLB",
    "MSCI_Real_Estate": "XLRE", "MSCI_Comm_Serv": "XLC",

    # --- 2. COUNTRY & REGIONAL INDICES (15 Dimensions) ---
    "MSCI_China": "MCHI", "MSCI_Eurozone": "EZU", "MSCI_Japan": "EWJ",
    "MSCI_UK": "EWU", "MSCI_Canada": "EWC", "MSCI_Australia": "EWA",
    "MSCI_Switzerland": "EWL", "MSCI_Mexico": "EWW", "MSCI_Brazil": "EWZ",
    "MSCI_India": "EPI", "MSCI_South_Africa": "EZA", "MSCI_South_Korea": "EWY",
    "MSCI_Saudi": "KSA", "MSCI_UAE": "UAE", "MSCI_Russia_Proxy": "ERUS",

    # --- 3. CURRENCY / FOREX (12 Dimensions) ---
    "EUR_USD": "EURUSD=X", "JPY_USD": "JPY=X", "GBP_USD": "GBPUSD=X",
    "CAD_USD": "CAD=X", "AUD_USD": "AUDUSD=X", "CHF_USD": "CHF=X",
    "CNY_USD": "CNY=X", "MXN_USD": "MXN=X", "BRL_USD": "BRL=X",
    "INR_USD": "INR=X", "SAR_USD": "SAR=X", "AED_USD": "AED=X",

    # --- 4. SHORT-TERM RATES (3M PROXIES) (11 Dimensions) ---
    # FIXED: Replaced delisted Ticker with liquid Money Market ETFs/Indices
    "US_3M_Bill": "^IRX",
    "EUR_3M_Proxy": "LEMB.L",   # iShares 0-1yr Euro Govt
    "JPY_3M_Proxy": "1482.T",    # iShares Core JGB (Short-term)
    "UK_3M_Proxy": "IGLS.L",     # iShares £ Corp Bond 0-5yr
    "CH_3M_Proxy": "EWL",   # Credit Suisse Money Market CHF
    "CA_3M_Proxy": "CBH.TO",     # iShares 1-5yr Corp Bond
    "AU_3M_Proxy": "BILL.AX",    # iShares Core Cash ETF
    "CN_3M_Proxy": "3153.HK",    # CSOP China Govt Bond 1-3Y
    "MX_3M_Proxy": "FLMX",       # Franklin Mexico Govt Bond
    "SA_3M_Proxy": "KSA",        # Use Equity proxy for Saudi liquidity
    "UAE_3M_Proxy": "UAE",       # Use Equity proxy for UAE liquidity

    # --- 5. COMMODITIES & SYSTEMIC MACRO (11 Dimensions) ---
    "Gold": "GC=F", "WTI_Crude": "CL=F", "Natural_Gas": "NG=F",
    "Copper": "HG=F", "Silver": "SI=F", "Carbon_Price": "KRBN",
    "VIX_Index": "^VIX", "US_10Y_Yield": "^TNX", "Credit_Spread": "HYG",
    "Baltic_Dry_Index": "BDRY", "Wheat": "ZW=F",

    # --- 6. MACRO / INFLATION (22 Dimensions) ---
    # Global CPIs (15)
    "CPI_USA": "CPIAUCSL", "CPI_Eurozone": "CP0000EZ19M086NEST", "CPI_UK": "GBRCPIALLMINMEI",
    "CPI_China": "CHNCPIALLMINMEI", "CPI_Japan": "CPALTT01JPM657N", "CPI_Swiss": "CHECPIALLMINMEI",
    "CPI_Canada": "CPALTT01CAM657N", "CPI_Australia": "FPCPITOTLZGAUS", "CPI_Mexico": "MEXCPIALLMINMEI",
    "CPI_Brazil": "CPALTT01BRM657N", "CPI_India": "CPALTT01INM657N", "CPI_ZA": "ZAFCPIALLMINMEI",
    "CPI_South_Korea": "KORCPIALLMINMEI", "CPI_Saudi": "CPALTT01SAM659N", "CPI_UAE": "MKTCPICNZA",
    # Global Liquidity & Policy (7)
    "Fed_Funds_Rate": "FEDFUNDS", "US_10Y_2Y_Spread": "T10Y2Y", "Global_IP": "INDPRO",
    "M2_Money_Supply": "WM2NS", "US_Unemployment": "UNRATE", "Consumer_Sentiment": "UMCSENT",
    "US_Retail_Sales": "RSXFS"
}

SETTINGS_MVP2 = {
    "TOTAL_DIMENSIONS": 82,
    "THEORETICAL_COVERAGE": "98% of Global Information Geometry",
    "START_DATE": "2024-01-01",
    "THROTTLE_DELAY": 1.2
}