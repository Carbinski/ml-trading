from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from src.backtest.constants import TRADING_DAYS
from src.backtest.engine import BacktestResult


@dataclass
class WindowMetrics:
    n_days: int
    cagr: float
    vol: float
    sharpe: float
    max_dd: float
    turnover: float
    active_sharpe: float
    premium_mean_annual: float
    selection_mean_annual: float
    premium_t_monthly: float
    selection_t_monthly: float
    yearly: dict[int, float] = field(default_factory=dict)
    beta_ew: float = math.nan
    alpha_ew_annual: float = math.nan
    beta_spy: float = math.nan
    alpha_spy_annual: float = math.nan
    cost_drag_annual: float = math.nan


def window_slice(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp | None) -> pd.Series:
    mask = series.index >= start
    if end is not None:
        mask &= series.index < end
    return series.loc[mask]


def _sharpe(daily: pd.Series) -> float:
    if len(daily) < 2:
        return math.nan
    sigma = float(daily.std(ddof=1))
    if not math.isfinite(sigma) or sigma == 0.0:
        return math.nan
    return float(daily.mean() / sigma * math.sqrt(TRADING_DAYS))


def _cagr(daily: pd.Series) -> float:
    if len(daily) == 0:
        return math.nan
    growth = float((1.0 + daily).prod())
    years = len(daily) / TRADING_DAYS
    if years <= 0 or growth <= 0:
        return math.nan
    return growth ** (1.0 / years) - 1.0


def _max_drawdown(daily: pd.Series) -> float:
    if len(daily) == 0:
        return math.nan
    equity = (1.0 + daily).cumprod()
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def _monthly(daily: pd.Series) -> pd.Series:
    if daily.empty:
        return daily
    return (1.0 + daily).resample("ME").prod() - 1.0


def _tstat(monthly: pd.Series) -> float:
    monthly = monthly.dropna()
    if len(monthly) < 3:
        return math.nan
    sigma = float(monthly.std(ddof=1))
    if not math.isfinite(sigma) or sigma == 0.0:
        return math.nan
    return float(monthly.mean() / (sigma / math.sqrt(len(monthly))))


def _beta_alpha(strategy: pd.Series, benchmark: pd.Series) -> tuple[float, float]:
    pair = pd.concat([strategy, benchmark], axis=1, keys=["s", "b"]).dropna()
    if len(pair) < 5:
        return math.nan, math.nan
    var = float(pair["b"].var(ddof=1))
    if not math.isfinite(var) or var == 0.0:
        return math.nan, math.nan
    beta = float(pair["s"].cov(pair["b"]) / var)
    alpha_daily = float(pair["s"].mean() - beta * pair["b"].mean())
    return beta, alpha_daily * TRADING_DAYS


def _yearly(daily: pd.Series) -> dict[int, float]:
    out: dict[int, float] = {}
    if daily.empty:
        return out
    for year, part in daily.groupby(daily.index.year):
        if len(part) < 20:
            continue
        out[int(year)] = float((1.0 + part).prod() - 1.0)
    return out


def summarize_window(
    result: BacktestResult,
    benchmark: BacktestResult,
    spy: pd.Series,
    cash_return: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
) -> WindowMetrics:
    net = window_slice(result.net, start, end)
    gross = window_slice(result.gross, start, end)
    turn = window_slice(result.stock_turnover, start, end)
    bench = window_slice(benchmark.net, start, end).reindex(net.index).fillna(0.0)
    spy_w = window_slice(spy, start, end).reindex(net.index).fillna(0.0)
    cash_w = window_slice(cash_return, start, end).reindex(net.index).fillna(0.0)
    active = net - bench
    premium = net - cash_w
    beta_ew, alpha_ew = _beta_alpha(net, bench)
    beta_spy, alpha_spy = _beta_alpha(net, spy_w)
    yearly = _yearly(net)
    return WindowMetrics(
        n_days=int(len(net)),
        cagr=_cagr(net),
        vol=float(net.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(net) > 1 else math.nan,
        sharpe=_sharpe(net),
        max_dd=_max_drawdown(net),
        turnover=float(turn.mean() * TRADING_DAYS) if len(turn) else math.nan,
        active_sharpe=_sharpe(active),
        premium_mean_annual=float(premium.mean() * TRADING_DAYS) if len(premium) else math.nan,
        selection_mean_annual=float(active.mean() * TRADING_DAYS) if len(active) else math.nan,
        premium_t_monthly=_tstat(_monthly(premium)),
        selection_t_monthly=_tstat(_monthly(active)),
        yearly=yearly,
        beta_ew=beta_ew,
        alpha_ew_annual=alpha_ew,
        beta_spy=beta_spy,
        alpha_spy_annual=alpha_spy,
        cost_drag_annual=float((gross - net).mean() * TRADING_DAYS) if len(net) else math.nan,
    )


def yearly_win_fraction(candidate: dict[int, float], champion: dict[int, float]) -> float:
    years = sorted(set(candidate) & set(champion))
    if not years:
        return 0.0
    wins = sum(1 for year in years if candidate[year] > champion[year])
    return wins / len(years)
