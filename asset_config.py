"""
Asset definitions for the live vol surface dashboard.
Mirrors greeks_live/asset_registry.py but self-contained.
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Asset:
    key: str
    display_name: str
    symbol: str                 # IBKR symbol
    asset_type: str             # "equity" or "futures"
    exchange: str
    currency: str = "USD"


ASSETS: Dict[str, Asset] = {
    "spy":   Asset("spy",   "SPY (S&P 500)",      "SPY",  "equity",  "SMART"),
    "qqq":   Asset("qqq",   "QQQ (NASDAQ)",       "QQQ",  "equity",  "SMART"),
    "iwm":   Asset("iwm",   "IWM (Russell 2000)", "IWM",  "equity",  "SMART"),
    "gld":   Asset("gld",   "GLD (Gold ETF)",     "GLD",  "equity",  "ARCA"),
    "slv":   Asset("slv",   "SLV (Silver ETF)",   "SLV",  "equity",  "ARCA"),
    "cper":  Asset("cper",  "CPER (Copper ETF)",  "CPER", "equity",  "ARCA"),
    "brent": Asset("brent", "Brent Crude",        "COIL", "futures", "NYMEX"),
    "wti":   Asset("wti",   "WTI Crude",          "CL",   "futures", "NYMEX"),
}

ASSET_KEYS = list(ASSETS.keys())


def get_asset(key: str) -> Asset:
    return ASSETS[key]
