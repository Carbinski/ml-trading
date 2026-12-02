"""Pre-registered windows, costs, and acceptance thresholds.

Numbers here were set before any strategy result. Do not edit them to
make a trial pass.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def cache_dir() -> Path:
    override = os.environ.get("BACKTEST_CACHE")
    if override:
        return Path(override)
    return REPO_ROOT / "data" / "backtest-cache"


# Preferred windows, end exclusive. resolve_windows() may fall back to a
# 50/30/20 calendar split when the cache does not cover these dates.
PREFERRED_WINDOWS: dict[str, tuple[str, str | None]] = {
    "train": ("2006-01-01", "2015-01-01"),
    "validation": ("2015-01-01", "2022-01-01"),
    "test": ("2022-01-01", None),
}

WARMUP_TRADING_DAYS = 252
EXECUTION_LAG = 1
MAX_GROSS = 1.0
STOCK_COST_BPS = 5.0
CASH_COST_BPS = 1.0
TRADING_DAYS = 252
MIN_HISTORY_FRAC = 0.8

# Acceptance versus the current champion.
MIN_SHARPE_OR_ACTIVE_DELTA = 0.05
MAX_OTHER_METRIC_DROP = 0.02
MIN_YEAR_WIN_FRAC = 0.5  # require strictly greater than this
MAX_DD_WORSEN = 0.02
MAX_TURNOVER_RATIO = 1.5
MAX_TRAIN_SHARPE_DROP = 0.10
PLATEAU_KEEP_FRAC = 0.5
PLATEAU_MAX_NEIGHBOR_LOSS = 0.02

MAX_ROUNDS = 4
MAX_TRIALS = 10
EMPTY_ROUNDS_TO_STOP = 2
MIN_EXPLOIT_FAMILIES = 2
MIN_EXPLORE_FAMILIES = 3

# Coarse labels for later sector caps. Not official GICS.
UNIVERSE: dict[str, str] = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "GOOGL": "Technology",
    "AMZN": "Consumer",
    "META": "Technology",
    "NVDA": "Technology",
    "AVGO": "Technology",
    "CSCO": "Technology",
    "INTC": "Technology",
    "IBM": "Technology",
    "ORCL": "Technology",
    "ADBE": "Technology",
    "CRM": "Technology",
    "AMD": "Technology",
    "QCOM": "Technology",
    "TXN": "Technology",
    "ACN": "Technology",
    "JPM": "Financials",
    "BAC": "Financials",
    "WFC": "Financials",
    "C": "Financials",
    "GS": "Financials",
    "MS": "Financials",
    "AXP": "Financials",
    "BLK": "Financials",
    "BRK-B": "Financials",
    "JNJ": "Health",
    "UNH": "Health",
    "PFE": "Health",
    "MRK": "Health",
    "ABBV": "Health",
    "LLY": "Health",
    "TMO": "Health",
    "ABT": "Health",
    "KO": "Consumer",
    "PEP": "Consumer",
    "PG": "Consumer",
    "WMT": "Consumer",
    "COST": "Consumer",
    "HD": "Consumer",
    "MCD": "Consumer",
    "NKE": "Consumer",
    "DIS": "Consumer",
    "CAT": "Industrial",
    "UNP": "Industrial",
    "HON": "Industrial",
    "BA": "Industrial",
    "LMT": "Industrial",
    "GE": "Industrial",
    "XOM": "Energy",
    "CVX": "Energy",
    "NEE": "Utilities",
    "DUK": "Utilities",
    "PLD": "RealEstate",
    "AMT": "RealEstate",
    "T": "Communication",
    "VZ": "Communication",
    "CMCSA": "Communication",
    "NFLX": "Communication",
}

MARKET = "SPY"
CASH = "SHY"
