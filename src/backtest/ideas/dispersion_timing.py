"""Hold 12-1 momentum only when cross-sectional dispersion is high.

The book is the champion's top quintile. On a month-end it is kept only when
the standard deviation of eligible 12-1 signals is strictly above the median
of the previous 36 month-end dispersions. The threshold uses prior months
only. Fewer than 24 prior dispersions, or fewer than 8 eligible names, and
that month is cash.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, month_end_dates, top_fraction_weights, trailing_return


@register
class DispersionTiming:
    """12-1 top quintile, gated by trailing cross-sectional dispersion."""

    name = "xsmom-dispersion-timing"
    family = "dispersion_timing"

    def __init__(
        self,
        history: int = 36,
        min_history: int = 24,
        min_names: int = 8,
    ) -> None:
        self.history = int(history)
        self.min_history = int(min_history)
        self.min_names = int(min_names)

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "history": self.history,
            "min_history": self.min_history,
            "min_names": self.min_names,
            "lookback": 252,
            "skip": 21,
            "top_frac": 0.20,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        signal = trailing_return(prices, 252, 21)
        eligible = investable_mask(prices, lookback=252) & signal.notna()
        weights = top_fraction_weights(signal, 0.20, eligible)
        dates = list(month_end_dates(prices.index))
        dispersions: list[float] = []
        for dt in dates:
            row = signal.loc[dt].where(eligible.loc[dt]).replace([np.inf, -np.inf], np.nan).dropna()
            if len(row) < self.min_names:
                dispersions.append(float("nan"))
            else:
                dispersions.append(float(row.std(ddof=1)))
        series = pd.Series(dispersions, index=pd.DatetimeIndex(dates))
        for i, dt in enumerate(dates):
            prior = series.iloc[max(0, i - self.history) : i].dropna()
            current = series.iloc[i]
            if len(prior) < self.min_history or not np.isfinite(current):
                weights.loc[dt] = 0.0
                continue
            if current <= float(prior.median()):
                weights.loc[dt] = 0.0
        return weights
