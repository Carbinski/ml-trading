"""12-1 residual momentum, top quintile.

Signal on day t sums beta-adjusted excess returns on sessions t-251 through
t-21. The beta on session s is the trailing covariance ratio ending on s, so
the sum never takes a residual, or a beta, from after t-21. Month-end weights
only. The engine applies the execution lag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.ideas import register
from src.backtest.market import Market
from src.backtest.signals import investable_mask, top_fraction_weights


def _session_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """pct_change. Missing or non-positive price or lag is NaN, not zero."""
    lagged = prices.shift(1)
    valid = prices.notna() & lagged.notna() & (prices > 0) & (lagged > 0)
    returns = prices.pct_change().where(valid)
    return returns.replace([np.inf, -np.inf], np.nan)


def _rolling_beta(
    excess: pd.DataFrame,
    spy_excess: pd.Series,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    """beta_t = rolling cov(excess, spy excess) / rolling var(spy excess) through t."""
    spy = spy_excess.reindex(excess.index)
    cov = excess.rolling(window, min_periods=min_periods).cov(spy)
    var = spy.rolling(window, min_periods=min_periods).var()
    beta = cov.div(var.where(var > 0), axis=0)
    return beta.replace([np.inf, -np.inf], np.nan)


@register
class ResidualMomentum:
    """Equal-weight the top quintile of 12-1 residual momentum. Long-only."""

    name = "residual-mom-12-1-top20"
    family = "residual_momentum"

    def __init__(self) -> None:
        self.lookback = 252
        self.skip = 21
        self.beta_window = 252
        self.beta_min_periods = 200
        self.signal_window = 231
        self.signal_min_periods = 180
        self.top_frac = 0.20

    @property
    def params(self) -> dict[str, float | int | str]:
        return {
            "lookback": self.lookback,
            "skip": self.skip,
            "beta_window": self.beta_window,
            "beta_min_periods": self.beta_min_periods,
            "signal_window": self.signal_window,
            "signal_min_periods": self.signal_min_periods,
            "top_frac": self.top_frac,
        }

    def _signal(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        stock_ret = _session_returns(prices)
        shy_ret = _session_returns(market.cash)
        spy_ret = _session_returns(market.spy)
        excess = stock_ret.sub(shy_ret, axis=0)
        spy_excess = spy_ret - shy_ret
        beta = _rolling_beta(
            excess,
            spy_excess,
            window=self.beta_window,
            min_periods=self.beta_min_periods,
        )
        # Same-session beta. Days after this residual are not in the estimate.
        residual = excess.sub(beta.mul(spy_excess, axis=0))
        residual = residual.replace([np.inf, -np.inf], np.nan)
        # shift(21) leaves out t-20..t. The 231-day sum is t-251..t-21.
        return residual.shift(self.skip).rolling(
            self.signal_window, min_periods=self.signal_min_periods
        ).sum()

    def target_weights(self, market: Market) -> pd.DataFrame:
        signal = self._signal(market)
        finite = pd.DataFrame(
            np.isfinite(signal.to_numpy()),
            index=signal.index,
            columns=signal.columns,
        )
        eligible = investable_mask(market.prices, lookback=self.lookback) & finite
        return top_fraction_weights(signal, self.top_frac, eligible)
