"""Generalization checks and one new round of ideas.

New ideas are accepted or rejected on the original universe's train and
validation windows only. The disjoint S&P book is then scored with the
frozen 12-1 rule. An idea that passed validation is confirmed once on that
disjoint book. It is not used to pick a further change.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.accept import decide
from src.backtest.data import load_market
from src.backtest.engine import run_backtest
from src.backtest.holdout import (
    cohort_half,
    download_holdout,
    load_holdout,
    long_history_names,
    subset_market,
)
from src.backtest.ideas import REGISTRY, load_ideas
from src.backtest.market import Market
from src.backtest.metrics import WindowMetrics, summarize_window
from src.backtest.run import _cash_return, _spy_return, resolve_windows, write_plot
from src.backtest.signals import investable_mask, month_end_dates
from src.backtest.strategies import CrossSectionalMomentum, EqualWeightMonthly

NEW_IDEAS = (
    "sector-neutral-12-1",
    "xsmom-spy-trend",
    "xsmom-inv-vol",
    "near-high-12-1-top20",
)
PLACEBO_SEEDS = tuple(range(20))
MIN_TRAIN_DAYS = 400


def _pack(metrics: WindowMetrics) -> dict:
    yearly = {str(year): value for year, value in metrics.yearly.items()}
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
        "yearly": yearly,
    }


def _score(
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


def _print_windows(label: str, scored: dict[str, WindowMetrics]) -> None:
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


def screen_ideas() -> dict:
    """Original universe only. The locked test of that universe is not read."""
    load_ideas()
    market = load_market()
    _, champion = _score(market, CrossSectionalMomentum(), include_test=False)
    print("original universe, champion, train and validation only")
    _print_windows("xsmom-12-1-top20", champion)
    trials = []
    accepted: list[str] = []
    for name in NEW_IDEAS:
        strategy = REGISTRY[name]()
        _, scored = _score(market, strategy, include_test=False)
        _print_windows(name, scored)
        ok, reasons = decide(
            champion["validation"],
            champion["train"],
            scored["validation"],
            scored["train"],
        )
        print(("accepted " if ok else "rejected ") + name)
        for reason in reasons:
            print(f"  {reason}")
        if ok:
            accepted.append(name)
        trials.append(
            {
                "name": name,
                "family": strategy.family,
                "accepted": ok,
                "reasons": reasons,
                "train": _pack(scored["train"]),
                "validation": _pack(scored["validation"]),
            }
        )
    winner = None
    if accepted:
        winner = max(
            accepted,
            key=lambda idea: next(
                row["validation"]["active_sharpe"] for row in trials if row["name"] == idea
            ),
        )
        print(f"confirmation candidate: {winner}")
    return {
        "champion_validation_sharpe": champion["validation"].sharpe,
        "trials": trials,
        "accepted": accepted,
        "confirmation_candidate": winner,
    }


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


def _contributors(result, prices: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp | None) -> dict:
    mask = result.weights.index >= start
    if end is not None:
        mask &= result.weights.index < end
    held = result.weights.loc[mask]
    returns = prices.pct_change().reindex(held.index)
    returns = returns.reindex(columns=held.columns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pnl = (held.fillna(0.0) * returns).sum(axis=0).sort_values(ascending=False)
    total = float(pnl.sum())
    top = [
        {"symbol": symbol, "pnl": float(value)}
        for symbol, value in pnl.head(8).items()
    ]
    top5 = float(pnl.head(5).sum())
    share = top5 / total if total else float("nan")
    return {"top": top, "top5_share_of_total_pnl": share, "total_pnl": total}


def _train_halves(market: Market) -> tuple[list[str], list[str]]:
    windows = resolve_windows(market.prices.index)
    start, end = windows["train"]
    window = market.prices.loc[(market.prices.index >= start) & (market.prices.index < end)]
    returns = {}
    for column in window.columns:
        series = window[column].dropna()
        if len(series) < MIN_TRAIN_DAYS:
            continue
        returns[column] = float(series.iloc[-1] / series.iloc[0] - 1.0)
    if len(returns) < 16:
        return [], []
    median = float(np.median(list(returns.values())))
    low = [name for name, value in returns.items() if value <= median]
    high = [name for name, value in returns.items() if value > median]
    return low, high


def _evaluate_market(market: Market, label: str, strategy) -> dict:
    result, scored = _score(market, strategy, include_test=True)
    _print_windows(f"{label} / {strategy.name} / n={market.prices.shape[1]}", scored)
    windows = resolve_windows(market.prices.index)
    start, end = windows["test"]
    contributors = _contributors(result, market.prices, start, end)
    top = ", ".join(
        f"{row['symbol']} {row['pnl']:.3f}" for row in contributors["top"][:5]
    )
    print(
        f"  test top pnl: {top} | top5 share {contributors['top5_share_of_total_pnl']:.2f}"
    )
    return {
        "n_names": int(market.prices.shape[1]),
        "metrics": {name: _pack(metrics) for name, metrics in scored.items()},
        "test_contributors": contributors,
        "result": result,
    }


def evaluate_holdout(confirmation: str | None) -> dict:
    download_holdout()
    history, meta = load_holdout("history")
    post, _ = load_holdout("post_addition")
    long_names = long_history_names(history)
    print(f"history names {history.prices.shape[1]}, long history through 2005 {len(long_names)}")
    frozen = CrossSectionalMomentum()
    history_eval = _evaluate_market(history, "holdout history", frozen)
    post_eval = _evaluate_market(post, "holdout post-addition", frozen)
    long_market = subset_market(history, long_names)
    long_eval = _evaluate_market(long_market, "holdout long history", frozen)

    halves = {}
    for half in (0, 1):
        names = [name for name in long_names if cohort_half(name) == half]
        halves[str(half)] = _evaluate_market(
            subset_market(long_market, names), f"hash half {half}", frozen
        )
        halves[str(half)].pop("result", None)

    low_names, high_names = _train_halves(long_market)
    train_split = {}
    if low_names and high_names:
        train_split["train_losers"] = _evaluate_market(
            subset_market(long_market, low_names), "train-return bottom half", frozen
        )
        train_split["train_winners"] = _evaluate_market(
            subset_market(long_market, high_names), "train-return top half", frozen
        )
        for key in train_split:
            train_split[key].pop("result", None)

    placebo_selection = []
    real_selection = long_eval["metrics"]["test"]["selection_mean_annual"]
    for seed in PLACEBO_SEEDS:
        _, scored = _score(long_market, RandomQuintile(seed), include_test=True)
        placebo_selection.append(scored["test"].selection_mean_annual)
        print(f"placebo {seed}: test selection {scored['test'].selection_mean_annual:.4f}")
    below = sum(value < real_selection for value in placebo_selection)
    placebo = {
        "seeds": len(PLACEBO_SEEDS),
        "real_test_selection_mean_annual": real_selection,
        "placebo_median": float(np.median(placebo_selection)),
        "placebo_mean": float(np.mean(placebo_selection)),
        "fraction_of_placebos_below_real": below / len(placebo_selection),
        "placebo_selection": placebo_selection,
    }
    print(
        f"placebo median selection {placebo['placebo_median']:.4f}, "
        f"real {real_selection:.4f}, fraction below {placebo['fraction_of_placebos_below_real']:.2f}"
    )

    confirmation_report = None
    if confirmation:
        load_ideas()
        strategy = REGISTRY[confirmation]()
        confirmation_report = {
            "name": confirmation,
            "long_history": _evaluate_market(long_market, "confirm long history", strategy),
            "post_addition": _evaluate_market(post, "confirm post-addition", strategy),
        }
        for key in confirmation_report:
            if key == "name":
                continue
            confirmation_report[key].pop("result", None)

    def _plot(market: Market, result, title: str, filename: str) -> None:
        bench = run_backtest(market, EqualWeightMonthly())
        spy = _spy_return(market)
        start, end = resolve_windows(market.prices.index)["test"]
        series = {
            "12-1": result.net.loc[start:],
            "equal weight": bench.net.loc[start:],
            "SPY": spy.loc[start:],
        }
        if end is not None:
            series = {name: values.loc[:end] for name, values in series.items()}
        write_plot(
            series,
            Path(__file__).resolve().parents[2] / "results" / "backtest" / filename,
            title,
        )

    _plot(
        long_market,
        long_eval["result"],
        "Disjoint long-history names, locked test, frozen 12-1",
        "generalization-long-history.png",
    )
    _plot(
        post,
        post_eval["result"],
        "Disjoint names after index addition, locked test, frozen 12-1",
        "generalization-post-addition.png",
    )

    # Original universe concentration on the already opened test window.
    original = load_market()
    original_eval = _evaluate_market(original, "original universe", frozen)

    def public(blob: dict) -> dict:
        return {key: value for key, value in blob.items() if key != "result"}

    return {
        "n_meta": len(meta),
        "history": public(history_eval),
        "post_addition": public(post_eval),
        "long_history": public(long_eval),
        "hash_halves": halves,
        "train_return_split": train_split,
        "placebo": placebo,
        "confirmation": confirmation_report,
        "original_test_contributors": original_eval["test_contributors"],
        "original_test_metrics": original_eval["metrics"]["test"],
    }


def main() -> None:
    ideas = screen_ideas()
    holdout = evaluate_holdout(ideas["confirmation_candidate"])
    payload = {"ideas_on_original_validation": ideas, "holdout": holdout}
    dest = Path(__file__).resolve().parents[2] / "results" / "backtest" / "generalization.json"

    def _default(obj):
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, pd.Timestamp):
            return obj.strftime("%Y-%m-%d")
        raise TypeError(f"{type(obj).__name__} is not JSON serializable")

    dest.write_text(json.dumps(payload, indent=2, default=_default))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
