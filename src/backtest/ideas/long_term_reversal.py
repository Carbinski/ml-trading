"""Long-term losers, excluding the last year.

The signal is the return from 48 months ago to 12 months ago: a 36-month
formation that does not include the most recent year. Each month holds the
worst quintile, equal weight. This is the multi-year reversal, not the
one-month reversal.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights, trailing_return


@register
class LongTermReversal:
    """Bottom quintile of the 36-month return ending 12 months ago."""

    name = "ltr-36-skip12-bottom20"
    family = "long_term_reversal"

    def __init__(self, lookback: int = 1008, skip: int = 252, top_frac: float = 0.20) -> None:
        if lookback <= skip:
            raise ValueError("lookback must exceed skip")
        self.lookback = int(lookback)
        self.skip = int(skip)
        self.top_frac = float(top_frac)

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"lookback": self.lookback, "skip": self.skip, "top_frac": self.top_frac}

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        signal = trailing_return(prices, self.lookback, self.skip)
        eligible = investable_mask(prices, lookback=self.lookback) & signal.notna()
        return top_fraction_weights(-signal, self.top_frac, eligible)
