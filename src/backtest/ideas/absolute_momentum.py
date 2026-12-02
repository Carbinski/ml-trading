"""12-1 top quintile, then drop names that lose to SHY.

Membership matches CrossSectionalMomentum. A name keeps its baseline weight
only when its 12-1 return is strictly above SHY over that same window.
Dropped weight stays in cash: no replacement name and no renormalization.
Month-end decisions only. The engine applies the execution lag.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import trailing_return
from src.backtest.strategies import CrossSectionalMomentum


@register
class AbsoluteMomentumFilter:
    """Baseline top quintile with an absolute SHY hurdle. Long-only."""

    name = "xsmom-absolute-filter"
    family = "absolute_momentum"

    def __init__(self) -> None:
        self._baseline = CrossSectionalMomentum()
        self.hurdle = "shy-12-1"

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            **self._baseline.params,
            "hurdle": self.hurdle,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        base = self._baseline.target_weights(market)
        stock_mom = trailing_return(prices, 252, 21)

        cash = market.cash.reindex(prices.index)
        lagged = cash.shift(21)
        earlier = cash.shift(252)
        # Missing or non-positive lagged SHY prices are not a hurdle.
        shy_ok = lagged.notna() & earlier.notna() & (lagged > 0) & (earlier > 0)
        shy_mom = (lagged / earlier - 1.0).where(shy_ok)

        # Series hurdle broadcasts across columns. NaN hurdle -> not kept.
        kept = stock_mom.gt(shy_mom, axis=0)
        kept = kept.reindex(index=base.index, columns=base.columns).fillna(False)

        weights = base.copy()
        decision = weights.notna().any(axis=1)
        weights.loc[decision] = weights.loc[decision].where(kept.loc[decision], 0.0)
        return weights
