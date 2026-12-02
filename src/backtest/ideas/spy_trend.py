"""Baseline 12-1 book, flat when SPY closes under its 200-session average.

The average uses SPY closes through the decision day. Weights are not shifted
here. The engine still lags execution by one session.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.strategies import CrossSectionalMomentum


@register
class SpyTrendFilter:
    name = "xsmom-spy-trend"
    family = "spy_trend"

    def __init__(self, sma_window: int = 200) -> None:
        self.sma_window = sma_window
        self._baseline = CrossSectionalMomentum()

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"sma_window": self.sma_window, **self._baseline.params}

    def target_weights(self, market: Market) -> pd.DataFrame:
        base = self._baseline.target_weights(market)
        average = market.spy.rolling(self.sma_window, min_periods=self.sma_window).mean()
        risk_on = market.spy > average
        weights = base.copy()
        decision = weights.notna().any(axis=1)
        off = decision & ~risk_on.reindex(weights.index).fillna(False)
        weights.loc[off] = 0.0
        return weights
