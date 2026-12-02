"""Same 12-1 top quintile, weighted by inverse 63-session volatility.

Names in the quintile with a missing or non-positive vol are left in cash.
The remaining weights are renormalized to 1. Vol uses returns through the
decision close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import month_end_dates
from src.backtest.strategies import CrossSectionalMomentum


def _session_returns(prices: pd.DataFrame) -> pd.DataFrame:
    lagged = prices.shift(1)
    valid = prices.notna() & lagged.notna() & (prices > 0) & (lagged > 0)
    returns = prices.pct_change().where(valid)
    return returns.replace([np.inf, -np.inf], np.nan)


@register
class InverseVolMomentum:
    name = "xsmom-inv-vol"
    family = "inv_vol"

    def __init__(self, vol_window: int = 63, min_periods: int = 50) -> None:
        self.vol_window = vol_window
        self.min_periods = min_periods
        self._baseline = CrossSectionalMomentum()

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "vol_window": self.vol_window,
            "min_periods": self.min_periods,
            **self._baseline.params,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        base = self._baseline.target_weights(market)
        vol = _session_returns(market.prices).rolling(
            self.vol_window, min_periods=self.min_periods
        ).std(ddof=1)
        weights = base.copy()
        for dt in month_end_dates(base.index):
            if not base.loc[dt].notna().any():
                continue
            picks = base.loc[dt][base.loc[dt] > 0].index
            scale = vol.loc[dt, picks].replace([np.inf, -np.inf], np.nan)
            scale = scale.where(scale > 0).dropna()
            alloc = pd.Series(0.0, index=base.columns)
            if not scale.empty:
                inv = 1.0 / scale
                alloc[inv.index] = inv / inv.sum()
            weights.loc[dt] = alloc
        return weights
