"""Average of 6-1, 9-1, and 12-1 cross-sectional momentum ranks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights, trailing_return


@register
class EnsembleHorizonMomentum:
    """Equal-weight the top quintile of the average percentile rank.

    Each leg is a trailing return with skip 21. Ranks use only prices
    through the decision close. The engine applies execution lag.
    """

    name = "xsmom-ensemble-6-9-12"
    family = "ensemble_horizon"

    def __init__(self) -> None:
        self.lookbacks = (126, 189, 252)
        self.skip = 21
        self.top_frac = 0.20
        self.eligibility_lookback = 252

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "lookbacks": "126,189,252",
            "skip": self.skip,
            "top_frac": self.top_frac,
            "eligibility_lookback": self.eligibility_lookback,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        ranks = [
            trailing_return(prices, lookback, self.skip).rank(axis=1, pct=True)
            for lookback in self.lookbacks
        ]
        # Sum propagates NaN, so the blend is finite only when all three ranks are.
        averaged = (ranks[0] + ranks[1] + ranks[2]) / 3.0
        finite = pd.DataFrame(
            np.isfinite(averaged.to_numpy()),
            index=averaged.index,
            columns=averaged.columns,
        )
        eligible = investable_mask(prices, lookback=self.eligibility_lookback) & finite
        return top_fraction_weights(averaged, self.top_frac, eligible)
