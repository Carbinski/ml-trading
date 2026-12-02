"""Top quintile by closeness to the prior 12-month high.

The high and the price in the ratio both end 21 sessions before the decision
close, so the last month is left out. The engine applies the execution lag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights


@register
class NearHighMomentum:
    name = "near-high-12-1-top20"
    family = "near_high"

    def __init__(self, lookback: int = 252, skip: int = 21, top_frac: float = 0.20) -> None:
        self.lookback = lookback
        self.skip = skip
        self.top_frac = top_frac

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"lookback": self.lookback, "skip": self.skip, "top_frac": self.top_frac}

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        lagged = prices.shift(self.skip)
        high = lagged.rolling(self.lookback, min_periods=self.lookback).max()
        signal = (lagged / high).where(high > 0)
        finite = pd.DataFrame(
            np.isfinite(signal.to_numpy()),
            index=signal.index,
            columns=signal.columns,
        )
        eligible = investable_mask(prices, lookback=self.lookback) & finite
        return top_fraction_weights(signal, self.top_frac, eligible)
