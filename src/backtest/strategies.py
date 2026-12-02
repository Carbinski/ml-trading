from __future__ import annotations

import pandas as pd

from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights, trailing_return


class CrossSectionalMomentum:
    """12-1 momentum, top quintile, equal weight. Literature baseline."""

    family = "xsmom"

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        top_frac: float = 0.20,
        name: str = "xsmom-12-1-top20",
    ) -> None:
        if lookback <= skip:
            raise ValueError("lookback must exceed skip")
        if not 0.0 < top_frac <= 1.0:
            raise ValueError("top_frac must be in (0, 1]")
        self.lookback = int(lookback)
        self.skip = int(skip)
        self.top_frac = float(top_frac)
        self.name = name

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "lookback": self.lookback,
            "skip": self.skip,
            "top_frac": self.top_frac,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        signal = trailing_return(prices, self.lookback, self.skip)
        eligible = investable_mask(prices, lookback=self.lookback) & signal.notna()
        return top_fraction_weights(signal, self.top_frac, eligible)


class EqualWeightMonthly:
    """Month-end equal weight of every investable name. Same cost model as the strategy."""

    name = "ew-monthly"
    family = "benchmark"

    @property
    def params(self) -> dict[str, float | int | str]:
        return {"lookback": 252}

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        eligible = investable_mask(prices, lookback=252)
        # Constant signal so the top fraction is the whole eligible set.
        signal = eligible.astype(float).where(eligible)
        return top_fraction_weights(signal, top_frac=1.0, eligible=eligible)
