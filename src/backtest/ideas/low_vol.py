"""Lowest trailing volatility, bottom quintile.

Each month hold the 20% of investable names with the lowest trailing
volatility. This is not a momentum rank. Volatility on day t uses simple
returns through the close of t. The engine applies the execution lag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights


def _session_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """pct_change. Missing or non-positive price or lag is NaN, not zero."""
    lagged = prices.shift(1)
    valid = prices.notna() & lagged.notna() & (prices > 0) & (lagged > 0)
    returns = prices.pct_change().where(valid)
    return returns.replace([np.inf, -np.inf], np.nan)


@register
class LowVolatility:
    """Equal-weight the lowest quintile of 63-session volatility. Long-only."""

    name = "low-vol-63-bottom20"
    family = "low_vol"

    def __init__(self) -> None:
        self.vol_window = 63
        self.min_periods = 50
        self.top_frac = 0.20

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "vol_window": self.vol_window,
            "min_periods": self.min_periods,
            "top_frac": self.top_frac,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        returns = _session_returns(prices)
        # Backward window ending at t. Not annualized: scale does not change rank.
        vol = returns.rolling(self.vol_window, min_periods=self.min_periods).std(ddof=1)
        vol = vol.replace([np.inf, -np.inf], np.nan)
        finite = pd.DataFrame(
            np.isfinite(vol.to_numpy()),
            index=vol.index,
            columns=vol.columns,
        )
        eligible = investable_mask(prices, lookback=252) & finite & (vol > 0)
        # Negate so the top fraction is the lowest volatility.
        return top_fraction_weights(-vol, self.top_frac, eligible)
