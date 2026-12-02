"""Cap the baseline 12-1 book at 15% trailing volatility.

The ranking is unchanged. Decision-day weights are scaled by
min(1, 0.15 / unmanaged trailing vol). The engine applies the execution lag.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.strategies import CrossSectionalMomentum

_TARGET_VOL = 0.15
_VOL_WINDOW = 63
_ANNUALIZATION = 252


@register
class VolTargetMomentum:
    """Time-varying de-risking of the 12-1 top-quintile book. No new ranking."""

    name = "xsmom-vol-target-15"
    family = "vol_target"

    def __init__(self) -> None:
        self.target_vol = _TARGET_VOL
        self.vol_window = _VOL_WINDOW
        self._baseline = CrossSectionalMomentum()

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "target_vol": self.target_vol,
            "vol_window": self.vol_window,
            **self._baseline.params,
        }

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        base = self._baseline.target_weights(market)
        base = base.reindex(index=prices.index, columns=prices.columns)

        # Unmanaged lagged holdings, used only to measure past volatility.
        # shift(1) matches the engine lag: the weight decided at t is not
        # in the return that ends at t. Do not feed scaled weights back in.
        unmanaged = base.shift(1).ffill().fillna(0.0)
        previous = prices.shift(1)
        price_ok = prices.notna() & previous.notna() & (prices > 0) & (previous > 0)
        unmanaged = unmanaged.where(price_ok, 0.0)

        stock_ret = prices.pct_change().where(price_ok, 0.0)
        stock_ret = stock_ret.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        stock_pnl = (unmanaged * stock_ret).sum(axis=1)

        cash_weight = (1.0 - unmanaged.sum(axis=1)).clip(lower=0.0)
        cash = market.cash
        cash_prev = cash.shift(1)
        cash_ok = cash.notna() & cash_prev.notna() & (cash > 0) & (cash_prev > 0)
        cash_ret = cash.pct_change().where(cash_ok, 0.0)
        cash_ret = cash_ret.replace([np.inf, -np.inf], 0.0).fillna(0.0)

        # Known at the close of t. Invalid price days contribute 0.
        unmanaged_ret = (stock_pnl + cash_weight * cash_ret).replace(
            [np.inf, -np.inf], np.nan
        )

        trailing_vol = unmanaged_ret.rolling(
            self.vol_window, min_periods=self.vol_window
        ).std(ddof=1) * math.sqrt(_ANNUALIZATION)

        scale = pd.Series(1.0, index=prices.index, dtype=float)
        usable = trailing_vol.notna() & np.isfinite(trailing_vol) & (trailing_vol > 0.0)
        scale.loc[usable] = np.minimum(
            1.0, self.target_vol / trailing_vol.loc[usable].to_numpy()
        )

        # Non-decision days are NaN on `base`, so they stay NaN. No leverage.
        return base.mul(scale, axis=0)
