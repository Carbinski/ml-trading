"""Score one strategy against equal weight. No universe choice lives here."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.market import Market
from src.backtest.metrics import WindowMetrics, summarize_window
from src.backtest.run import _cash_return, _spy_return, resolve_windows
from src.backtest.signals import investable_mask, month_end_dates
from src.backtest.strategies import EqualWeightMonthly

PLACEBO_SEEDS = tuple(range(20))


def pack_window(metrics: WindowMetrics) -> dict:
    return {
        "n_days": metrics.n_days,
        "cagr": metrics.cagr,
        "vol": metrics.vol,
        "sharpe": metrics.sharpe,
        "max_dd": metrics.max_dd,
        "turnover": metrics.turnover,
        "active_sharpe": metrics.active_sharpe,
        "premium_mean_annual": metrics.premium_mean_annual,
        "selection_mean_annual": metrics.selection_mean_annual,
        "premium_t_monthly": metrics.premium_t_monthly,
        "selection_t_monthly": metrics.selection_t_monthly,
        "beta_spy": metrics.beta_spy,
        "alpha_spy_annual": metrics.alpha_spy_annual,
        "yearly": {str(year): value for year, value in metrics.yearly.items()},
    }


def score_windows(
    market: Market,
    strategy,
    include_test: bool,
) -> tuple[object, dict[str, WindowMetrics]]:
    result = run_backtest(market, strategy)
    bench = run_backtest(market, EqualWeightMonthly())
    windows = resolve_windows(market.prices.index)
    spy = _spy_return(market)
    cash = _cash_return(market)
    names = ["train", "validation"] + (["test"] if include_test else [])
    scored = {
        name: summarize_window(result, bench, spy, cash, *windows[name]) for name in names
    }
    return result, scored


def print_windows(label: str, scored: dict[str, WindowMetrics]) -> None:
    print(label)
    print(
        f"{'window':<12} {'days':>6} {'CAGR':>8} {'Sharpe':>8} {'active':>8} "
        f"{'maxDD':>8} {'turn':>7} {'tPrem':>7} {'tSel':>7}"
    )
    for name, metrics in scored.items():
        print(
            f"{name:<12} {metrics.n_days:6d} {metrics.cagr:8.3f} {metrics.sharpe:8.3f} "
            f"{metrics.active_sharpe:8.3f} {metrics.max_dd:8.3f} {metrics.turnover:7.2f} "
            f"{metrics.premium_t_monthly:7.2f} {metrics.selection_t_monthly:7.2f}"
        )


class RandomQuintile:
    """Each month, an equal-weight random quintile of the investable names."""

    family = "placebo"

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self.name = f"random-quintile-{seed}"
        self.params = {"seed": self.seed}

    def target_weights(self, market: Market) -> pd.DataFrame:
        prices = market.prices
        eligible = investable_mask(prices, lookback=252)
        weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        for index, dt in enumerate(month_end_dates(prices.index)):
            rng = np.random.default_rng(self.seed * 1_000_003 + index)
            mask = eligible.loc[dt].fillna(False).to_numpy()
            names = prices.columns[mask]
            alloc = pd.Series(0.0, index=prices.columns)
            if len(names) == 0:
                weights.loc[dt] = alloc
                continue
            n_pick = min(len(names), max(1, int(np.floor(len(names) * 0.20))))
            picks = rng.choice(names.to_numpy(), size=n_pick, replace=False)
            alloc[picks] = 1.0 / n_pick
            weights.loc[dt] = alloc
        return weights


def contributors(result, prices: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None) -> dict:
    mask = result.weights.index >= start
    if end is not None:
        mask &= result.weights.index < end
    held = result.weights.loc[mask]
    returns = prices.pct_change().reindex(held.index)
    returns = returns.reindex(columns=held.columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pnl = (held.fillna(0.0) * returns).sum(axis=0).sort_values(ascending=False)
    total = float(pnl.sum())
    top = [{"symbol": symbol, "pnl": float(value)} for symbol, value in pnl.head(8).items()]
    top5 = float(pnl.head(5).sum())
    share = top5 / total if total else float("nan")
    return {"top": top, "top5_share_of_total_pnl": share, "total_pnl": total}


def evaluate_book(market: Market, label: str, strategy) -> dict:
    result, scored = score_windows(market, strategy, include_test=True)
    print_windows(f"{label} / {strategy.name} / n={market.prices.shape[1]}", scored)
    windows = resolve_windows(market.prices.index)
    start, end = windows["test"]
    rows = contributors(result, market.prices, start, end)
    top = ", ".join(f"{row['symbol']} {row['pnl']:.3f}" for row in rows["top"][:5])
    print(f"  test top pnl: {top} | top5 share {rows['top5_share_of_total_pnl']:.2f}")
    return {
        "n_names": int(market.prices.shape[1]),
        "metrics": {name: pack_window(metrics) for name, metrics in scored.items()},
        "test_contributors": rows,
        "result": result,
    }
