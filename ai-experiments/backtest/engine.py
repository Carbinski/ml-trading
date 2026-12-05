"""Lagged long-only backtest.

`target_weights` is known at the close of day t. Holdings that earn the
close-to-close return ending at t+EXECUTION_LAG start from that weight.
Default lag is 1: the signal close is the trade close, and the first return
earned is the next session.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.constants import (
    CASH_COST_BPS,
    EXECUTION_LAG,
    MAX_GROSS,
    STOCK_COST_BPS,
)
from backtest.market import Market


@dataclass
class BacktestResult:
    name: str
    family: str
    params: dict
    net: pd.Series
    gross: pd.Series
    stock_turnover: pd.Series
    cash_turnover: pd.Series
    weights: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _price_returns(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = prices.notna() & prices.shift(1).notna() & (prices > 0) & (prices.shift(1) > 0)
    returns = prices.pct_change().where(valid, 0.0)
    returns = returns.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return returns, valid


def series_return(prices: pd.Series) -> pd.Series:
    """Close-to-close simple return. A missing or non-positive price earns 0."""
    valid = prices.notna() & prices.shift(1).notna() & (prices > 0) & (prices.shift(1) > 0)
    returns = prices.pct_change().where(valid, 0.0)
    return returns.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def run_backtest(
    market: Market,
    strategy,
    stock_cost_bps: float = STOCK_COST_BPS,
    cash_cost_bps: float = CASH_COST_BPS,
    max_gross: float = MAX_GROSS,
    execution_lag: int = EXECUTION_LAG,
) -> BacktestResult:
    if execution_lag < 1:
        raise ValueError("execution_lag must be >= 1 so the signal close is not earned")
    warnings: list[str] = []
    raw = strategy.target_weights(market)
    target = raw.reindex(index=market.prices.index, columns=market.prices.columns)
    if (target.fillna(0.0) < -1e-8).any().any():
        warnings.append("negative weights clipped to zero")
    target = target.clip(lower=0.0)

    decided = target.notna().any(axis=1)
    target = target.where(~decided, target.fillna(0.0))
    gross_exposure = target.sum(axis=1, min_count=1)
    over = gross_exposure > max_gross + 1e-10
    if bool(over.fillna(False).any()):
        warnings.append("gross exposure scaled down to max_gross")
        scale = (max_gross / gross_exposure).where(over, 1.0)
        target = target.mul(scale.fillna(1.0), axis=0)

    held = target.shift(execution_lag).ffill().fillna(0.0)
    returns, valid = _price_returns(market.prices)
    held = held.where(valid, 0.0)
    held = held.clip(lower=0.0)

    asset_pnl = (held * returns).sum(axis=1)
    cash_weight = (1.0 - held.sum(axis=1)).clip(lower=0.0)
    cash_ret = series_return(market.cash)
    gross = asset_pnl + cash_weight * cash_ret

    held_prev = held.shift(1).fillna(0.0)
    stock_turnover = (held - held_prev).abs().sum(axis=1)
    cash_prev = (1.0 - held_prev.sum(axis=1)).clip(lower=0.0)
    cash_turnover = (cash_weight - cash_prev).abs()
    cost = stock_turnover * (stock_cost_bps / 10_000.0) + cash_turnover * (
        cash_cost_bps / 10_000.0
    )
    net = gross - cost
    net.name = strategy.name
    return BacktestResult(
        name=strategy.name,
        family=getattr(strategy, "family", "unknown"),
        params=dict(getattr(strategy, "params", {})),
        net=net,
        gross=gross,
        stock_turnover=stock_turnover,
        cash_turnover=cash_turnover,
        weights=held,
        warnings=warnings,
    )
