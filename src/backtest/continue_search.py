"""Score the pre-registered continuation rounds.

Round A always runs. Round B runs only when round A accepts nothing.
Validation decides. The locked test of the original universe is not read.
The disjoint book is used only after a validation acceptance, and only once,
for the single idea with the highest validation active Sharpe.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.backtest.accept import decide, plateau_ok
from src.backtest.constants import MIN_SHARPE_OR_ACTIVE_DELTA
from src.backtest.data import load_market
from src.backtest.generalize import _pack, _print_windows, _score
from src.backtest.holdout import download_holdout, load_holdout, long_history_names, subset_market
from src.backtest.ideas import REGISTRY, load_ideas
from src.backtest.ideas.lookback import MomentumLookback
from src.backtest.strategies import CrossSectionalMomentum

ROUND_A = (
    "xsmom-dispersion-timing",
    "ltr-36-skip12-bottom20",
    "max-21-bottom20",
)
ROUND_B = (
    "seasonal-month-12-24-36",
    "xsmom-6-1-top20",
    "xsmom-skip-january",
)
LOOKBACK_NEIGHBORS = (63, 189)


def _trial(market, champion: dict, strategy) -> dict:
    _, scored = _score(market, strategy, include_test=False)
    _print_windows(strategy.name, scored)
    ok, reasons = decide(
        champion["validation"],
        champion["train"],
        scored["validation"],
        scored["train"],
    )
    return {
        "name": strategy.name,
        "family": strategy.family,
        "accepted": ok,
        "reasons": reasons,
        "train": _pack(scored["train"]),
        "validation": _pack(scored["validation"]),
        "_validation_metrics": scored["validation"],
    }


def _lookback_plateau(market, champion: dict, trial: dict) -> dict:
    """Neighbors run only after decide() passes. They are not candidates."""
    if not trial["accepted"]:
        trial["plateau"] = "not run"
        return trial
    objective = (
        "active_sharpe"
        if trial["_validation_metrics"].active_sharpe - champion["validation"].active_sharpe
        >= MIN_SHARPE_OR_ACTIVE_DELTA
        else "sharpe"
    )
    center_delta = getattr(trial["_validation_metrics"], objective) - getattr(
        champion["validation"], objective
    )
    neighbor_deltas = []
    neighbor_rows = []
    for lookback in LOOKBACK_NEIGHBORS:
        name = f"xsmom-{lookback // 21}-1-neighbor"
        _, scored = _score(market, MomentumLookback(lookback, name), include_test=False)
        delta = getattr(scored["validation"], objective) - getattr(champion["validation"], objective)
        neighbor_deltas.append(delta)
        neighbor_rows.append({"name": name, "lookback": lookback, "delta": delta})
        _print_windows(name, scored)
    ok, message = plateau_ok(center_delta, neighbor_deltas)
    trial["plateau_objective"] = objective
    trial["plateau_center_delta"] = center_delta
    trial["plateau_neighbors"] = neighbor_rows
    trial["plateau"] = message
    if not ok:
        trial["accepted"] = False
        trial["reasons"] = list(trial["reasons"]) + [message]
    return trial


def _public(trial: dict) -> dict:
    return {key: value for key, value in trial.items() if not key.startswith("_")}


def _confirm(name: str) -> dict:
    download_holdout()
    history, _ = load_holdout("history")
    post, _ = load_holdout("post_addition")
    long_market = subset_market(history, long_history_names(history))
    strategy = REGISTRY[name]()
    report = {}
    for label, market in (("long_history", long_market), ("post_addition", post)):
        _, scored = _score(market, strategy, include_test=True)
        _print_windows(f"confirm {label} / {name}", scored)
        report[label] = {window: _pack(metrics) for window, metrics in scored.items()}
    return report


def main() -> None:
    load_ideas()
    market = load_market()
    _, champion = _score(market, CrossSectionalMomentum(), include_test=False)
    _print_windows("champion xsmom-12-1-top20", champion)

    round_a = []
    for name in ROUND_A:
        print(("\n" + name))
        round_a.append(_trial(market, champion, REGISTRY[name]()))
    accepted = [row["name"] for row in round_a if row["accepted"]]

    round_b: list[dict] = []
    if not accepted:
        print("\nround A accepted nothing; scoring round B")
        for name in ROUND_B:
            print(("\n" + name))
            trial = _trial(market, champion, REGISTRY[name]())
            if name == "xsmom-6-1-top20":
                trial = _lookback_plateau(market, champion, trial)
            round_b.append(trial)
        accepted = [row["name"] for row in round_b if row["accepted"]]

    winner = None
    confirmation = None
    if accepted:
        pool = round_a + round_b
        winner = max(
            accepted,
            key=lambda idea: next(
                row["_validation_metrics"].active_sharpe for row in pool if row["name"] == idea
            ),
        )
        print(f"\nvalidation winner: {winner}")
        confirmation = _confirm(winner)

    payload = {
        "champion": "xsmom-12-1-top20",
        "locked_test_used_to_choose": False,
        "round_a": [_public(row) for row in round_a],
        "round_b": [_public(row) for row in round_b],
        "accepted": accepted,
        "winner": winner,
        "confirmation": confirmation,
    }
    dest = Path(__file__).resolve().parents[2] / "results" / "backtest" / "continuation.json"
    dest.write_text(json.dumps(payload, indent=2, default=_json_default))
    print(f"wrote {dest}")
    print(f"accepted: {accepted or 'none'}")


def _json_default(obj):
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


if __name__ == "__main__":
    main()
