"""Score one strategy against equal weight. No universe choice lives here."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest.constants import PREFERRED_WINDOWS, WARMUP_TRADING_DAYS
from backtest.engine import run_backtest, series_return
from backtest.market import Market
from backtest.metrics import WindowMetrics, summarize_window
from backtest.signals import investable_mask, month_end_dates
from backtest.strategies import EqualWeightMonthly

PLACEBO_SEEDS = tuple(range(20))


def resolve_windows(index: pd.DatetimeIndex) -> dict[str, tuple[pd.Timestamp, pd.Timestamp | None]]:
    """Pick score windows from the calendar only, never from returns."""
    index = pd.DatetimeIndex(pd.DatetimeIndex(index).unique()).sort_values()
    if len(index) <= WARMUP_TRADING_DAYS + 50:
        raise ValueError("not enough sessions to score")
    first = index.min()
    warmup_done = index[WARMUP_TRADING_DAYS]
    preferred_start = pd.Timestamp(PREFERRED_WINDOWS["train"][0])
    if first <= pd.Timestamp("2004-06-01") and warmup_done <= preferred_start:
        return {
            name: (pd.Timestamp(start), None if end is None else pd.Timestamp(end))
            for name, (start, end) in PREFERRED_WINDOWS.items()
        }
    usable = index[index >= warmup_done]
    cut1 = int(len(usable) * 0.50)
    cut2 = int(len(usable) * 0.80)
    return {
        "train": (pd.Timestamp(usable[0]), pd.Timestamp(usable[cut1])),
        "validation": (pd.Timestamp(usable[cut1]), pd.Timestamp(usable[cut2])),
        "test": (pd.Timestamp(usable[cut2]), None),
    }


def placebo_stats(real: float, draws: list[float]) -> dict:
    below = sum(value < real for value in draws)
    return {
        "seeds": len(draws),
        "real_test_selection_mean_annual": real,
        "placebo_median": float(np.median(draws)),
        "placebo_mean": float(np.mean(draws)),
        "fraction_of_placebos_below_real": below / len(draws),
        "placebo_min": float(np.min(draws)),
        "placebo_max": float(np.max(draws)),
    }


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
    spy = series_return(market.spy)
    cash = series_return(market.cash)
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
