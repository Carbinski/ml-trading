"""Same-calendar-month return, averaged over three lags.

At each month-end the signal is the mean of the returns earned in that same
calendar month 12, 24, and 36 months earlier. Each lag is the change from the
previous month-end to that month-end. A name needs all three lags. The book
holds the top quintile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, month_end_dates, top_fraction_weights


@register
class SeasonalMomentum:
    """Top quintile of the average same-month return at lags 12, 24, and 36."""

    name = "seasonal-month-12-24-36"
    family = "seasonal"

    def __init__(self, lags: tuple[int, ...] = (12, 24, 36), top_frac: float = 0.20) -> None:
        self.lags = tuple(int(lag) for lag in lags)
        self.top_frac = float(top_frac)

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"lags": ",".join(str(lag) for lag in self.lags), "top_frac": self.top_frac}

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        dates = list(month_end_dates(prices.index))
        signal = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        need = max(self.lags) + 1
        for i, dt in enumerate(dates):
            if i < need:
                continue
            parts: list[pd.Series] = []
            for lag in self.lags:
                end_px = prices.loc[dates[i - lag]]
                start_px = prices.loc[dates[i - lag - 1]]
                valid = end_px.notna() & start_px.notna() & (end_px > 0) & (start_px > 0)
                parts.append((end_px / start_px - 1.0).where(valid))
            stacked = pd.concat(parts, axis=1)
            signal.loc[dt] = stacked.mean(axis=1).where(stacked.notna().all(axis=1))
        eligible = investable_mask(prices, lookback=252) & signal.notna()
        return top_fraction_weights(signal, self.top_frac, eligible)
