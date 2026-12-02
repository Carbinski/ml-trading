"""Trailing signals and month-end weight construction.

Helpers here use current and past prices only (shifts and backward rolling
windows). Execution lag is the engine's job.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.constants import MIN_HISTORY_FRAC, WARMUP_TRADING_DAYS


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.DatetimeIndex(index).unique()).sort_values()
    if len(index) == 0:
        return pd.DatetimeIndex([])
    series = pd.Series(index, index=index)
    last = series.groupby(series.index.to_period("M")).tail(1)
    return pd.DatetimeIndex(last.index)


def investable_mask(
    prices: pd.DataFrame,
    lookback: int = WARMUP_TRADING_DAYS,
    min_frac: float = MIN_HISTORY_FRAC,
) -> pd.DataFrame:
    observed = prices.notna().astype(float).rolling(lookback, min_periods=lookback).sum()
    return observed >= (lookback * min_frac)


def trailing_return(prices: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    if lookback <= skip or skip < 0:
        raise ValueError("need lookback > skip >= 0")
    lagged = prices.shift(skip)
    base = prices.shift(lookback)
    return lagged / base - 1.0


def top_fraction_weights(
    signal: pd.DataFrame,
    top_frac: float,
    eligible: pd.DataFrame,
) -> pd.DataFrame:
    """Equal-weight the top fraction on month-ends. Other days stay NaN."""
    if not 0.0 < top_frac <= 1.0:
        raise ValueError("top_frac must be in (0, 1]")
    weights = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    eligible = eligible.reindex(index=signal.index, columns=signal.columns).fillna(False)
    for dt in month_end_dates(signal.index):
        row = signal.loc[dt].where(eligible.loc[dt]).replace([np.inf, -np.inf], np.nan).dropna()
        alloc = pd.Series(0.0, index=signal.columns)
        if row.empty:
            weights.loc[dt] = alloc
            continue
        n_pick = min(len(row), max(1, int(np.floor(len(row) * top_frac))))
        picks = row.nlargest(n_pick).index
        alloc[picks] = 1.0 / n_pick
        weights.loc[dt] = alloc
    return weights
