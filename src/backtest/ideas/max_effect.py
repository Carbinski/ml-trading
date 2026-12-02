"""Avoid the names with the largest recent daily jump.

Each month holds the quintile with the lowest maximum daily return over the
last 21 sessions. The window ends at the decision close. A single spike is
enough to push a name out. This is the lottery-payoff rank, not trailing
volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights


def max_daily_return(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    lagged = prices.shift(1)
    valid = prices.notna() & lagged.notna() & (prices > 0) & (lagged > 0)
    returns = prices.pct_change().where(valid).replace([np.inf, -np.inf], np.nan)
    return returns.rolling(window, min_periods=window).max()


@register
class MaxEffect:
    """Equal-weight the lowest quintile of 21-session maximum daily return."""

    name = "max-21-bottom20"
    family = "max_effect"

    def __init__(
        self,
        window: int = 21,
        top_frac: float = 0.20,
        investable_lookback: int = 252,
    ) -> None:
        self.window = int(window)
        self.top_frac = float(top_frac)
        self.investable_lookback = int(investable_lookback)

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "window": self.window,
            "top_frac": self.top_frac,
            "investable_lookback": self.investable_lookback,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        extreme = max_daily_return(prices, self.window)
        finite = pd.DataFrame(
            np.isfinite(extreme.to_numpy(dtype=float)),
            index=extreme.index,
            columns=extreme.columns,
        )
        eligible = investable_mask(prices, lookback=self.investable_lookback) & finite
        return top_fraction_weights(-extreme, self.top_frac, eligible)
