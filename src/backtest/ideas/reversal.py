"""One-month short-term reversal, bottom quintile.

Signal on day t is the trailing 21-session return through the close of t.
That is a different signal from 12-1 momentum. The engine lags execution
by one session. Decision-day weights only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights, trailing_return


@register
class OneMonthReversal:
    """Equal-weight the worst quintile of the most recent 21-session return."""

    name = "reversal-1m-bottom20"
    family = "reversal"

    def __init__(self) -> None:
        self.lookback = 21
        self.skip = 0
        self.top_frac = 0.20

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "lookback": self.lookback,
            "skip": self.skip,
            "top_frac": self.top_frac,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        signal = trailing_return(prices, lookback=self.lookback, skip=self.skip)
        finite = pd.DataFrame(
            np.isfinite(signal.to_numpy()),
            index=signal.index,
            columns=signal.columns,
        )
        eligible = investable_mask(prices, lookback=252) & finite
        return top_fraction_weights(-signal, top_frac=self.top_frac, eligible=eligible)
