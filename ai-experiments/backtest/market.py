from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Market:
    """Point-in-time prices. `prices` columns are the stock universe only.

    `members` is optional. When set, it is True on dates a column was in the
    tradable universe. The original 59-name book leaves it empty.
    """

    prices: pd.DataFrame
    spy: pd.Series
    cash: pd.Series
    sectors: dict[str, str]
    members: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.prices.index, pd.DatetimeIndex):
            raise TypeError("prices index must be a DatetimeIndex")
        if self.prices.index.has_duplicates:
            raise ValueError("duplicate price dates")
        if not self.prices.index.is_monotonic_increasing:
            raise ValueError("prices must be sorted ascending")
        if not self.spy.index.equals(self.prices.index):
            raise ValueError("spy index must match prices")
        if not self.cash.index.equals(self.prices.index):
            raise ValueError("cash index must match prices")
        if self.members is not None:
            if not self.members.index.equals(self.prices.index):
                raise ValueError("members index must match prices")
            if list(self.members.columns) != list(self.prices.columns):
                raise ValueError("members columns must match prices")
