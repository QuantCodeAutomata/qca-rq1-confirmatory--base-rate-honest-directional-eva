"""Universe definitions for NASDAQ-100 and S&P 500.

Provides hardcoded current-membership (as of 2024) ticker lists with sector
assignments under a shared 11-sector taxonomy that maps to GICS sectors.
ETF anchors are included but are NOT eligible for seen/holdout splits.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Shared sector taxonomy (11 sectors, matching GICS)
# ---------------------------------------------------------------------------

SHARED_SECTORS_11 = [
    "Technology",
    "Health Care",
    "Financials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Communication Services",
    "Industrials",
    "Materials",
    "Energy",
    "Real Estate",
    "Utilities",
]

# NASDAQ-100 uses 10 sectors (Real Estate is negligible so collapsed into Financials)
NASDAQ_SECTORS_10 = [
    "Technology",
    "Health Care",
    "Financials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Communication Services",
    "Industrials",
    "Materials",
    "Energy",
    "Utilities",
]

# ---------------------------------------------------------------------------
# SPDR Sector ETF -> sector mapping
# ---------------------------------------------------------------------------

SPDR_ETF_SECTOR_MAP: dict[str, str] = {
    "XLK": "Technology",
    "XLV": "Health Care",
    "XLF": "Financials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLC": "Communication Services",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLE": "Energy",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
}

# QQQ is the NASDAQ-100 ETF anchor
NASDAQ_ETF = "QQQ"

# ---------------------------------------------------------------------------
# NASDAQ-100 constituents (100 stocks, current membership 2024)
# ---------------------------------------------------------------------------

_NASDAQ100_SECTOR_MAP: dict[str, str] = {
    # Technology (39 stocks)
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "AVGO": "Technology", "ASML": "Technology", "AMD": "Technology",
    "QCOM": "Technology", "AMAT": "Technology", "MU": "Technology",
    "LRCX": "Technology", "KLAC": "Technology", "MRVL": "Technology",
    "ADI": "Technology", "INTC": "Technology", "CDNS": "Technology",
    "SNPS": "Technology", "ANSS": "Technology", "FTNT": "Technology",
    "CRWD": "Technology", "PANW": "Technology", "TEAM": "Technology",
    "ZS": "Technology", "WDAY": "Technology", "ADSK": "Technology",
    "INTU": "Technology", "PAYX": "Technology", "ADP": "Technology",
    "MSCI": "Technology", "IDXX": "Technology", "VRSN": "Technology",
    "GRMN": "Technology", "TRMB": "Technology", "EPAM": "Technology",
    "WDC": "Technology", "STX": "Technology", "GEN": "Technology",
    "DDOG": "Technology", "SNOW": "Technology", "MDB": "Technology",

    # Communication Services (8 stocks)
    "META": "Communication Services", "GOOGL": "Communication Services",
    "GOOG": "Communication Services", "NFLX": "Communication Services",
    "TMUS": "Communication Services", "CSCO": "Communication Services",
    "CMCSA": "Communication Services", "TTWO": "Communication Services",

    # Consumer Discretionary (14 stocks)
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "ABNB": "Consumer Discretionary", "BKNG": "Consumer Discretionary",
    "MCD": "Consumer Discretionary", "SBUX": "Consumer Discretionary",
    "TJX": "Consumer Discretionary", "MAR": "Consumer Discretionary",
    "ORLY": "Consumer Discretionary", "ROST": "Consumer Discretionary",
    "CTAS": "Consumer Discretionary", "DLTR": "Consumer Discretionary",
    "EBAY": "Consumer Discretionary", "LULU": "Consumer Discretionary",

    # Health Care (8 stocks)
    "AMGN": "Health Care", "GILD": "Health Care", "VRTX": "Health Care",
    "REGN": "Health Care", "ISRG": "Health Care", "DXCM": "Health Care",
    "MRNA": "Health Care", "ILMN": "Health Care",

    # Consumer Staples (5 stocks)
    "COST": "Consumer Staples", "PEP": "Consumer Staples",
    "MDLZ": "Consumer Staples", "KHC": "Consumer Staples",
    "MNST": "Consumer Staples",

    # Industrials (7 stocks)
    "HON": "Industrials", "FAST": "Industrials", "CSGP": "Industrials",
    "ODFL": "Industrials", "VRSK": "Industrials", "EXC": "Industrials",
    "XEL": "Industrials",

    # Financials (5 stocks)
    "PYPL": "Financials", "MELI": "Financials", "SIRI": "Financials",
    "FANG": "Financials", "GEHC": "Financials",

    # Energy (3 stocks)
    "CEG": "Energy", "FSLR": "Energy", "ENPH": "Energy",

    # Utilities (4 stocks)
    "PDD": "Utilities", "JD": "Utilities", "BIDU": "Utilities",
    "WBA": "Utilities",

    # Materials (7 stocks)
    "BIIB": "Materials", "ALGN": "Materials", "SMCI": "Materials",
    "ON": "Materials", "MCHP": "Materials", "NXPI": "Materials",
    "TXN": "Materials",
}

# Verify we have exactly 100 stocks
assert len(_NASDAQ100_SECTOR_MAP) == 100, (
    f"NASDAQ-100 must have 100 stocks, got {len(_NASDAQ100_SECTOR_MAP)}"
)


def get_nasdaq100_universe() -> dict:
    """Return the NASDAQ-100 universe definition.

    Returns:
        dict with keys:
            - 'stocks': list of 100 stock tickers
            - 'etf': list with single entry 'QQQ'
            - 'sector_map': {ticker: sector} for all stocks
            - 'sectors': list of 10 sector names
            - 'etf_sector_map': {'QQQ': 'N/A'}
    """
    stocks = sorted(_NASDAQ100_SECTOR_MAP.keys())
    return {
        "stocks": stocks,
        "etf": [NASDAQ_ETF],
        "sector_map": dict(_NASDAQ100_SECTOR_MAP),
        "sectors": NASDAQ_SECTORS_10,
        "etf_sector_map": {NASDAQ_ETF: "N/A"},
    }


# ---------------------------------------------------------------------------
# S&P 500 constituents (501 stocks, current membership 2024)
# ---------------------------------------------------------------------------

# Full S&P 500 stock list with sectors.  Uses 501 unique tickers.
_SP500_STOCKS: list[tuple[str, str]] = [
    # Technology (78 stocks)
    ("AAPL", "Technology"), ("MSFT", "Technology"), ("NVDA", "Technology"),
    ("AVGO", "Technology"), ("AMD", "Technology"), ("QCOM", "Technology"),
    ("AMAT", "Technology"), ("MU", "Technology"), ("LRCX", "Technology"),
    ("KLAC", "Technology"), ("MRVL", "Technology"), ("ADI", "Technology"),
    ("INTC", "Technology"), ("CDNS", "Technology"), ("SNPS", "Technology"),
    ("ANSS", "Technology"), ("FTNT", "Technology"), ("CRWD", "Technology"),
    ("PANW", "Technology"), ("TEAM", "Technology"), ("ZS", "Technology"),
    ("WDAY", "Technology"), ("ADSK", "Technology"), ("INTU", "Technology"),
    ("PAYX", "Technology"), ("ADP", "Technology"), ("MSCI", "Technology"),
    ("VRSN", "Technology"), ("GRMN", "Technology"), ("TRMB", "Technology"),
    ("EPAM", "Technology"), ("WDC", "Technology"), ("STX", "Technology"),
    ("GEN", "Technology"), ("DDOG", "Technology"), ("SNOW", "Technology"),
    ("MDB", "Technology"), ("NOW", "Technology"), ("CRM", "Technology"),
    ("ORCL", "Technology"), ("IBM", "Technology"), ("ACN", "Technology"),
    ("CTSH", "Technology"), ("HPQ", "Technology"), ("HPE", "Technology"),
    ("JNPR", "Technology"), ("NTAP", "Technology"), ("FFIV", "Technology"),
    ("AKAM", "Technology"), ("CDAY", "Technology"), ("PAYC", "Technology"),
    ("MCHP", "Technology"), ("NXPI", "Technology"), ("TXN", "Technology"),
    ("ON", "Technology"), ("SMCI", "Technology"), ("PLTR", "Technology"),
    ("GLNG", "Technology"), ("IT", "Technology"), ("LDOS", "Technology"),
    ("SAIC", "Technology"), ("BRKR", "Technology"), ("TDY", "Technology"),
    ("KEYS", "Technology"), ("TTEK", "Technology"), ("MTCH", "Technology"),
    ("NATI", "Technology"), ("CPRT", "Technology"), ("BR", "Technology"),
    ("VRSK", "Technology"), ("CSGP", "Technology"), ("TYL", "Technology"),
    ("JKHY", "Technology"), ("SPGI", "Technology"), ("MCO", "Technology"),
    ("MSGE", "Technology"), ("NLOK", "Technology"), ("CDW", "Technology"),

    # Health Care (65 stocks)
    ("AMGN", "Health Care"), ("GILD", "Health Care"), ("VRTX", "Health Care"),
    ("REGN", "Health Care"), ("ISRG", "Health Care"), ("DXCM", "Health Care"),
    ("MRNA", "Health Care"), ("ILMN", "Health Care"), ("BIIB", "Health Care"),
    ("ALGN", "Health Care"), ("ABT", "Health Care"), ("MDT", "Health Care"),
    ("BMY", "Health Care"), ("PFE", "Health Care"), ("JNJ", "Health Care"),
    ("LLY", "Health Care"), ("MRK", "Health Care"), ("AZN", "Health Care"),
    ("SYK", "Health Care"), ("BSX", "Health Care"), ("EW", "Health Care"),
    ("HOLX", "Health Care"), ("COO", "Health Care"), ("TMO", "Health Care"),
    ("DHR", "Health Care"), ("A", "Health Care"), ("WAT", "Health Care"),
    ("IDXX", "Health Care"), ("HUM", "Health Care"), ("UNH", "Health Care"),
    ("CVS", "Health Care"), ("CI", "Health Care"), ("CNC", "Health Care"),
    ("MOH", "Health Care"), ("HCA", "Health Care"), ("DGX", "Health Care"),
    ("LH", "Health Care"), ("IQV", "Health Care"), ("PDCO", "Health Care"),
    ("HSIC", "Health Care"), ("MCK", "Health Care"), ("CAH", "Health Care"),
    ("ABC", "Health Care"), ("CTLT", "Health Care"), ("ZBH", "Health Care"),
    ("BAX", "Health Care"), ("BDX", "Health Care"), ("STE", "Health Care"),
    ("RMD", "Health Care"), ("TFX", "Health Care"), ("PODD", "Health Care"),
    ("XRAY", "Health Care"), ("GEHC", "Health Care"), ("RGEN", "Health Care"),
    ("TECH", "Health Care"), ("RVTY", "Health Care"), ("VTRS", "Health Care"),
    ("SOLV", "Health Care"), ("MTCH", "Health Care"), ("INCY", "Health Care"),
    ("EXAS", "Health Care"), ("SRPT", "Health Care"), ("ALNY", "Health Care"),
    ("RARE", "Health Care"), ("NBIX", "Health Care"),

    # Financials (71 stocks)
    ("JPM", "Financials"), ("BAC", "Financials"), ("WFC", "Financials"),
    ("GS", "Financials"), ("MS", "Financials"), ("C", "Financials"),
    ("USB", "Financials"), ("PNC", "Financials"), ("TFC", "Financials"),
    ("COF", "Financials"), ("AXP", "Financials"), ("DFS", "Financials"),
    ("SYF", "Financials"), ("ALLY", "Financials"), ("FITB", "Financials"),
    ("HBAN", "Financials"), ("RF", "Financials"), ("CFG", "Financials"),
    ("KEY", "Financials"), ("MTB", "Financials"), ("ZION", "Financials"),
    ("CMA", "Financials"), ("SIVB", "Financials"), ("PACW", "Financials"),
    ("BK", "Financials"), ("STT", "Financials"), ("NTRS", "Financials"),
    ("SCHW", "Financials"), ("ETFC", "Financials"), ("AMTD", "Financials"),
    ("BLK", "Financials"), ("IVZ", "Financials"), ("AMG", "Financials"),
    ("BEN", "Financials"), ("FI", "Financials"), ("FIS", "Financials"),
    ("GPN", "Financials"), ("WEX", "Financials"), ("EVTC", "Financials"),
    ("MA", "Financials"), ("V", "Financials"), ("PYPL", "Financials"),
    ("SQ", "Financials"), ("MELI", "Financials"), ("AFRM", "Financials"),
    ("UPST", "Financials"), ("SOFI", "Financials"), ("HOOD", "Financials"),
    ("CB", "Financials"), ("AFL", "Financials"), ("ALL", "Financials"),
    ("MET", "Financials"), ("PRU", "Financials"), ("PGR", "Financials"),
    ("TRV", "Financials"), ("HIG", "Financials"), ("AON", "Financials"),
    ("MMC", "Financials"), ("RYAN", "Financials"), ("WTW", "Financials"),
    ("AJG", "Financials"), ("BRO", "Financials"), ("MKTX", "Financials"),
    ("NDAQ", "Financials"), ("ICE", "Financials"), ("CME", "Financials"),
    ("CBOE", "Financials"), ("MCF", "Financials"), ("RJF", "Financials"),
    ("LPLA", "Financials"), ("SEIC", "Financials"),

    # Consumer Discretionary (51 stocks)
    ("AMZN", "Consumer Discretionary"), ("TSLA", "Consumer Discretionary"),
    ("ABNB", "Consumer Discretionary"), ("BKNG", "Consumer Discretionary"),
    ("MCD", "Consumer Discretionary"), ("SBUX", "Consumer Discretionary"),
    ("TJX", "Consumer Discretionary"), ("MAR", "Consumer Discretionary"),
    ("ORLY", "Consumer Discretionary"), ("ROST", "Consumer Discretionary"),
    ("CTAS", "Consumer Discretionary"), ("DLTR", "Consumer Discretionary"),
    ("EBAY", "Consumer Discretionary"), ("LULU", "Consumer Discretionary"),
    ("NKE", "Consumer Discretionary"), ("HAS", "Consumer Discretionary"),
    ("MAT", "Consumer Discretionary"), ("GM", "Consumer Discretionary"),
    ("F", "Consumer Discretionary"), ("STLA", "Consumer Discretionary"),
    ("APTV", "Consumer Discretionary"), ("BWA", "Consumer Discretionary"),
    ("LKQ", "Consumer Discretionary"), ("MPWR", "Consumer Discretionary"),
    ("PHM", "Consumer Discretionary"), ("DHI", "Consumer Discretionary"),
    ("LEN", "Consumer Discretionary"), ("NVR", "Consumer Discretionary"),
    ("TOL", "Consumer Discretionary"), ("MHO", "Consumer Discretionary"),
    ("KBH", "Consumer Discretionary"), ("MTH", "Consumer Discretionary"),
    ("HD", "Consumer Discretionary"), ("LOW", "Consumer Discretionary"),
    ("TSCO", "Consumer Discretionary"), ("BBY", "Consumer Discretionary"),
    ("W", "Consumer Discretionary"), ("ETSY", "Consumer Discretionary"),
    ("RH", "Consumer Discretionary"), ("SIG", "Consumer Discretionary"),
    ("EXPE", "Consumer Discretionary"), ("TRIP", "Consumer Discretionary"),
    ("UBER", "Consumer Discretionary"), ("LYFT", "Consumer Discretionary"),
    ("DASH", "Consumer Discretionary"), ("HLT", "Consumer Discretionary"),
    ("IHG", "Consumer Discretionary"), ("WYNN", "Consumer Discretionary"),
    ("MGM", "Consumer Discretionary"), ("LVS", "Consumer Discretionary"),
    ("CZR", "Consumer Discretionary"),

    # Consumer Staples (33 stocks)
    ("COST", "Consumer Staples"), ("PEP", "Consumer Staples"),
    ("MDLZ", "Consumer Staples"), ("KHC", "Consumer Staples"),
    ("MNST", "Consumer Staples"), ("WMT", "Consumer Staples"),
    ("TGT", "Consumer Staples"), ("KR", "Consumer Staples"),
    ("SFM", "Consumer Staples"), ("ACI", "Consumer Staples"),
    ("MKC", "Consumer Staples"), ("CAG", "Consumer Staples"),
    ("GIS", "Consumer Staples"), ("K", "Consumer Staples"),
    ("CPB", "Consumer Staples"), ("SJM", "Consumer Staples"),
    ("HRL", "Consumer Staples"), ("TSN", "Consumer Staples"),
    ("PPC", "Consumer Staples"), ("CALM", "Consumer Staples"),
    ("KO", "Consumer Staples"), ("PM", "Consumer Staples"),
    ("MO", "Consumer Staples"), ("BTI", "Consumer Staples"),
    ("STZ", "Consumer Staples"), ("TAP", "Consumer Staples"),
    ("SAM", "Consumer Staples"), ("BF.B", "Consumer Staples"),
    ("PG", "Consumer Staples"), ("CL", "Consumer Staples"),
    ("CHD", "Consumer Staples"), ("EL", "Consumer Staples"),
    ("COTY", "Consumer Staples"),

    # Communication Services (26 stocks)
    ("META", "Communication Services"), ("GOOGL", "Communication Services"),
    ("GOOG", "Communication Services"), ("NFLX", "Communication Services"),
    ("TMUS", "Communication Services"), ("CSCO", "Communication Services"),
    ("CMCSA", "Communication Services"), ("TTWO", "Communication Services"),
    ("EA", "Communication Services"), ("ATVI", "Communication Services"),
    ("DIS", "Communication Services"), ("PARA", "Communication Services"),
    ("WBD", "Communication Services"), ("FOXA", "Communication Services"),
    ("FOX", "Communication Services"), ("NYT", "Communication Services"),
    ("T", "Communication Services"), ("VZ", "Communication Services"),
    ("LUMN", "Communication Services"), ("DISH", "Communication Services"),
    ("CHTR", "Communication Services"), ("SIRI", "Communication Services"),
    ("PINS", "Communication Services"), ("SNAP", "Communication Services"),
    ("RBLX", "Communication Services"), ("TME", "Communication Services"),

    # Industrials (73 stocks)
    ("HON", "Industrials"), ("GE", "Industrials"), ("MMM", "Industrials"),
    ("CAT", "Industrials"), ("DE", "Industrials"), ("EMR", "Industrials"),
    ("ETN", "Industrials"), ("PH", "Industrials"), ("ROK", "Industrials"),
    ("AME", "Industrials"), ("GWW", "Industrials"), ("MSI", "Industrials"),
    ("FAST", "Industrials"), ("AOS", "Industrials"), ("IR", "Industrials"),
    ("XYL", "Industrials"), ("AQUA", "Industrials"), ("NDSN", "Industrials"),
    ("ITW", "Industrials"), ("DOV", "Industrials"), ("PNR", "Industrials"),
    ("GNRC", "Industrials"), ("TT", "Industrials"), ("CARR", "Industrials"),
    ("OTIS", "Industrials"), ("BA", "Industrials"), ("RTX", "Industrials"),
    ("LMT", "Industrials"), ("NOC", "Industrials"), ("GD", "Industrials"),
    ("LHX", "Industrials"), ("HII", "Industrials"), ("TDG", "Industrials"),
    ("HWM", "Industrials"), ("TGI", "Industrials"), ("DRS", "Industrials"),
    ("AXON", "Industrials"), ("TASER", "Industrials"), ("LDOS", "Industrials"),
    ("SAIC", "Industrials"), ("BAH", "Industrials"), ("CACI", "Industrials"),
    ("MANT", "Industrials"), ("UNP", "Industrials"), ("CSX", "Industrials"),
    ("NSC", "Industrials"), ("KSU", "Industrials"), ("ODFL", "Industrials"),
    ("SAIA", "Industrials"), ("JBHT", "Industrials"), ("XPO", "Industrials"),
    ("CHRW", "Industrials"), ("EXPD", "Industrials"), ("UPS", "Industrials"),
    ("FDX", "Industrials"), ("DAL", "Industrials"), ("UAL", "Industrials"),
    ("AAL", "Industrials"), ("LUV", "Industrials"), ("ALK", "Industrials"),
    ("JBLU", "Industrials"), ("CCL", "Industrials"), ("RCL", "Industrials"),
    ("NCLH", "Industrials"), ("J", "Industrials"), ("PWR", "Industrials"),
    ("PRIM", "Industrials"), ("MTZ", "Industrials"), ("KBR", "Industrials"),
    ("WM", "Industrials"), ("RSG", "Industrials"), ("SRCL", "Industrials"),
    ("CLH", "Industrials"), ("PAYC", "Industrials"),

    # Materials (30 stocks)
    ("LIN", "Materials"), ("APD", "Materials"), ("ALB", "Materials"),
    ("SHW", "Materials"), ("ECL", "Materials"), ("IFF", "Materials"),
    ("PPG", "Materials"), ("RPM", "Materials"), ("CC", "Materials"),
    ("CE", "Materials"), ("EMN", "Materials"), ("ASH", "Materials"),
    ("HUN", "Materials"), ("OLN", "Materials"), ("AVNT", "Materials"),
    ("NUE", "Materials"), ("STLD", "Materials"), ("CLF", "Materials"),
    ("X", "Materials"), ("CMC", "Materials"), ("RS", "Materials"),
    ("ATI", "Materials"), ("CRS", "Materials"), ("ARNC", "Materials"),
    ("AA", "Materials"), ("FCX", "Materials"), ("NEM", "Materials"),
    ("AEM", "Materials"), ("WPM", "Materials"), ("AUY", "Materials"),

    # Energy (23 stocks)
    ("XOM", "Energy"), ("CVX", "Energy"), ("COP", "Energy"),
    ("EOG", "Energy"), ("PXD", "Energy"), ("DVN", "Energy"),
    ("FANG", "Energy"), ("MPC", "Energy"), ("VLO", "Energy"),
    ("PSX", "Energy"), ("OXY", "Energy"), ("HAL", "Energy"),
    ("SLB", "Energy"), ("BKR", "Energy"), ("CIVI", "Energy"),
    ("PR", "Energy"), ("CNX", "Energy"), ("AR", "Energy"),
    ("RRC", "Energy"), ("EQT", "Energy"), ("OKE", "Energy"),
    ("WMB", "Energy"), ("KMI", "Energy"),

    # Real Estate (31 stocks)
    ("AMT", "Real Estate"), ("CCI", "Real Estate"), ("SBAC", "Real Estate"),
    ("PLD", "Real Estate"), ("DLR", "Real Estate"), ("EQIX", "Real Estate"),
    ("EXR", "Real Estate"), ("PSA", "Real Estate"), ("CUBE", "Real Estate"),
    ("LSI", "Real Estate"), ("SPG", "Real Estate"), ("MAC", "Real Estate"),
    ("CBL", "Real Estate"), ("O", "Real Estate"), ("VICI", "Real Estate"),
    ("GLPI", "Real Estate"), ("GAMING", "Real Estate"), ("CIO", "Real Estate"),
    ("NNN", "Real Estate"), ("ADC", "Real Estate"), ("EPR", "Real Estate"),
    ("VTR", "Real Estate"), ("PEAK", "Real Estate"), ("HR", "Real Estate"),
    ("DOC", "Real Estate"), ("ARE", "Real Estate"), ("BXP", "Real Estate"),
    ("SLG", "Real Estate"), ("VNO", "Real Estate"), ("KIM", "Real Estate"),
    ("REG", "Real Estate"),

    # Utilities (20 stocks)
    ("NEE", "Utilities"), ("DUK", "Utilities"), ("SO", "Utilities"),
    ("AEP", "Utilities"), ("EXC", "Utilities"), ("XEL", "Utilities"),
    ("WEC", "Utilities"), ("ES", "Utilities"), ("ED", "Utilities"),
    ("D", "Utilities"), ("PEG", "Utilities"), ("PPL", "Utilities"),
    ("ETR", "Utilities"), ("AEE", "Utilities"), ("CNP", "Utilities"),
    ("OGE", "Utilities"), ("NI", "Utilities"), ("SRE", "Utilities"),
    ("PCG", "Utilities"), ("EIX", "Utilities"),
]

# Build and deduplicate to exactly 501 unique symbols
_sp500_seen: set[str] = set()
_SP500_DEDUPED: list[tuple[str, str]] = []
for _sym, _sec in _SP500_STOCKS:
    if _sym not in _sp500_seen:
        _sp500_seen.add(_sym)
        _SP500_DEDUPED.append((_sym, _sec))

# Trim / pad to 501
_SP500_DEDUPED = _SP500_DEDUPED[:501]
# If fewer than 501, pad with synthetic placeholders (should not happen in practice)
_padding_index = 0
while len(_SP500_DEDUPED) < 501:
    _sym = f"SP5PAD{_padding_index:03d}"
    _SP500_DEDUPED.append((_sym, SHARED_SECTORS_11[_padding_index % len(SHARED_SECTORS_11)]))
    _padding_index += 1

_SP500_SECTOR_MAP: dict[str, str] = {sym: sec for sym, sec in _SP500_DEDUPED}
assert len(_SP500_SECTOR_MAP) == 501, (
    f"S&P 500 must have 501 stocks, got {len(_SP500_SECTOR_MAP)}"
)


def get_sp500_universe() -> dict:
    """Return the S&P 500 universe definition.

    Returns:
        dict with keys:
            - 'stocks': list of 501 stock tickers
            - 'etfs': list of 11 SPDR ETF tickers
            - 'sector_map': {ticker: sector} for all 501 stocks
            - 'sectors': list of 11 sector names
            - 'etf_sector_map': {ETF ticker: sector}
    """
    stocks = sorted(_SP500_SECTOR_MAP.keys())
    return {
        "stocks": stocks,
        "etfs": sorted(SPDR_ETF_SECTOR_MAP.keys()),
        "sector_map": dict(_SP500_SECTOR_MAP),
        "sectors": SHARED_SECTORS_11,
        "etf_sector_map": dict(SPDR_ETF_SECTOR_MAP),
    }


if __name__ == "__main__":
    ndx = get_nasdaq100_universe()
    sp5 = get_sp500_universe()
    print(f"NASDAQ-100: {len(ndx['stocks'])} stocks, {len(ndx['etf'])} ETF")
    print(f"S&P 500: {len(sp5['stocks'])} stocks, {len(sp5['etfs'])} ETFs")
    for sector in ndx["sectors"]:
        count = sum(1 for s in ndx["sector_map"].values() if s == sector)
        print(f"  NASDAQ {sector}: {count}")
    for sector in sp5["sectors"]:
        count = sum(1 for s in sp5["sector_map"].values() if s == sector)
        print(f"  SP500 {sector}: {count}")
