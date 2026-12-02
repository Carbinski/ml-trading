"""Generalization checks and one new round of ideas.

New ideas are accepted or rejected on the original universe's train and
validation windows only. The disjoint S&P book is then scored with the
frozen 12-1 rule. An idea that passed validation is confirmed once on that
disjoint book. It is not used to pick a further change.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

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
from src.backtest.run import _spy_return, resolve_windows, write_plot
from src.backtest.score import (
    PLACEBO_SEEDS,
    RandomQuintile,
    evaluate_book,
    pack_window,
    print_windows,
    score_windows,
)
from src.backtest.serialize import write_payload
from src.backtest.strategies import CrossSectionalMomentum, EqualWeightMonthly

NEW_IDEAS = (
    "sector-neutral-12-1",
    "xsmom-spy-trend",
    "xsmom-inv-vol",
    "near-high-12-1-top20",
)
MIN_TRAIN_DAYS = 400


def screen_ideas() -> dict:
    """Original universe only. The locked test of that universe is not read."""
    load_ideas()
    market = load_market()
    _, champion = score_windows(market, CrossSectionalMomentum(), include_test=False)
    print("original universe, champion, train and validation only")
    print_windows("xsmom-12-1-top20", champion)
    trials = []
    accepted: list[str] = []
    for name in NEW_IDEAS:
        strategy = REGISTRY[name]()
        _, scored = score_windows(market, strategy, include_test=False)
        print_windows(name, scored)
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
                "train": pack_window(scored["train"]),
                "validation": pack_window(scored["validation"]),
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


def evaluate_holdout(confirmation: str | None) -> dict:
    download_holdout()
    history, meta = load_holdout("history")
    post, _ = load_holdout("post_addition")
    long_names = long_history_names(history)
    print(f"history names {history.prices.shape[1]}, long history through 2005 {len(long_names)}")
    frozen = CrossSectionalMomentum()
    history_eval = evaluate_book(history, "holdout history", frozen)
    post_eval = evaluate_book(post, "holdout post-addition", frozen)
    long_market = subset_market(history, long_names)
    long_eval = evaluate_book(long_market, "holdout long history", frozen)

    halves = {}
    for half in (0, 1):
        names = [name for name in long_names if cohort_half(name) == half]
        halves[str(half)] = evaluate_book(
            subset_market(long_market, names), f"hash half {half}", frozen
        )
        halves[str(half)].pop("result", None)

    low_names, high_names = _train_halves(long_market)
    train_split = {}
    if low_names and high_names:
        train_split["train_losers"] = evaluate_book(
            subset_market(long_market, low_names), "train-return bottom half", frozen
        )
        train_split["train_winners"] = evaluate_book(
            subset_market(long_market, high_names), "train-return top half", frozen
        )
        for key in train_split:
            train_split[key].pop("result", None)

    placebo_selection = []
    real_selection = long_eval["metrics"]["test"]["selection_mean_annual"]
    for seed in PLACEBO_SEEDS:
        _, scored = score_windows(long_market, RandomQuintile(seed), include_test=True)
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
            "long_history": evaluate_book(long_market, "confirm long history", strategy),
            "post_addition": evaluate_book(post, "confirm post-addition", strategy),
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
    original_eval = evaluate_book(original, "original universe", frozen)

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
    write_payload(dest, payload)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
