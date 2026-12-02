"""Single-horizon momentum with the champion's investable mask.

The center trial is 6-1. Neighbors at 3-1 and 9-1 exist only for the plateau
check. Investable history stays 252 sessions so the tweak does not change
who is allowed into the book.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights, trailing_return


class MomentumLookback:
    """Top quintile of one formation window, skip 21, 252-session investable mask."""

    family = "xsmom_lookback"

    def __init__(self, lookback: int, name: str) -> None:
        if lookback <= 21:
            raise ValueError("lookback must exceed the 21-session skip")
        self.lookback = int(lookback)
        self.name = name

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"lookback": self.lookback, "skip": 21, "top_frac": 0.20, "investable": 252}

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        signal = trailing_return(prices, self.lookback, 21)
        eligible = investable_mask(prices, lookback=252) & signal.notna()
        return top_fraction_weights(signal, 0.20, eligible)


@register
class MomentumSixOne(MomentumLookback):
    """6-1 momentum. Plateau neighbors are built by the search, not registered."""

    name = "xsmom-6-1-top20"

    def __init__(self) -> None:
        super().__init__(126, self.name)
