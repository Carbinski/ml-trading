"""12-1 momentum with equal weight across sectors.

Inside each sector that has at least four investable names, hold that
sector's top quintile. Each such sector gets the same total weight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, month_end_dates, trailing_return


@register
class SectorNeutralMomentum:
    name = "sector-neutral-12-1"
    family = "sector_neutral"

    def __init__(
        self,
        lookback: int = 252,
        skip: int = 21,
        top_frac: float = 0.20,
        min_names: int = 4,
    ) -> None:
        self.lookback = lookback
        self.skip = skip
        self.top_frac = top_frac
        self.min_names = min_names

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "lookback": self.lookback,
            "skip": self.skip,
            "top_frac": self.top_frac,
            "min_names": self.min_names,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        signal = trailing_return(prices, self.lookback, self.skip)
        eligible = investable_mask(prices, lookback=self.lookback) & signal.notna()
        grouped: dict[str, list[str]] = {}
        for column in prices.columns:
            grouped.setdefault(market.sectors.get(column, "Other"), []).append(column)
        weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        for dt in month_end_dates(prices.index):
            picks_by_sector: list[list[str]] = []
            for columns in grouped.values():
                row = signal.loc[dt, columns].where(eligible.loc[dt, columns]).dropna()
                if len(row) < self.min_names:
                    continue
                n_pick = min(len(row), max(1, int(np.floor(len(row) * self.top_frac))))
                picks_by_sector.append(list(row.nlargest(n_pick).index))
            alloc = pd.Series(0.0, index=prices.columns)
            if picks_by_sector:
                sector_weight = 1.0 / len(picks_by_sector)
                for picks in picks_by_sector:
                    share = sector_weight / len(picks)
                    for name in picks:
                        alloc[name] = share
            weights.loc[dt] = alloc
        return weights
