"""Accept or reject one trial against the current champion.

The rule is the one written in docs/backtest/plan.md. Objective deltas use
validation Sharpe and validation active Sharpe. Year wins use total returns.
"""

from __future__ import annotations

import math
import statistics

from src.backtest.constants import (
    MAX_DD_WORSEN,
    MAX_OTHER_METRIC_DROP,
    MAX_TRAIN_SHARPE_DROP,
    MAX_TURNOVER_RATIO,
    MIN_SHARPE_OR_ACTIVE_DELTA,
    MIN_YEAR_WIN_FRAC,
    PLATEAU_KEEP_FRAC,
    PLATEAU_MAX_NEIGHBOR_LOSS,
)
from src.backtest.metrics import WindowMetrics, yearly_win_fraction


def _ok(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def decide(
    champion_val: WindowMetrics,
    champion_train: WindowMetrics,
    candidate_val: WindowMetrics,
    candidate_train: WindowMetrics,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    needed = (
        champion_val.sharpe,
        champion_val.active_sharpe,
        champion_val.max_dd,
        champion_val.turnover,
        champion_val.cagr,
        candidate_val.sharpe,
        candidate_val.active_sharpe,
        candidate_val.max_dd,
        candidate_val.turnover,
        candidate_val.cagr,
        champion_train.sharpe,
        candidate_train.sharpe,
    )
    if not all(_ok(value) for value in needed):
        return False, ["non-finite metric"]

    d_sharpe = candidate_val.sharpe - champion_val.sharpe
    d_active = candidate_val.active_sharpe - champion_val.active_sharpe
    if d_sharpe < MIN_SHARPE_OR_ACTIVE_DELTA and d_active < MIN_SHARPE_OR_ACTIVE_DELTA:
        reasons.append(f"no lift (sharpe {d_sharpe:+.3f}, active {d_active:+.3f})")
    if d_sharpe >= MIN_SHARPE_OR_ACTIVE_DELTA and d_active < -MAX_OTHER_METRIC_DROP:
        reasons.append(f"active Sharpe fell {d_active:+.3f}")
    if d_active >= MIN_SHARPE_OR_ACTIVE_DELTA and d_sharpe < -MAX_OTHER_METRIC_DROP:
        reasons.append(f"Sharpe fell {d_sharpe:+.3f}")

    win_frac = yearly_win_fraction(candidate_val.yearly, champion_val.yearly)
    if not win_frac > MIN_YEAR_WIN_FRAC:
        reasons.append(f"year-win fraction {win_frac:.2f}")

    if candidate_val.max_dd < champion_val.max_dd - MAX_DD_WORSEN:
        reasons.append(
            f"drawdown {candidate_val.max_dd:.3f} vs {champion_val.max_dd:.3f}"
        )
    if candidate_val.turnover > champion_val.turnover * MAX_TURNOVER_RATIO:
        reasons.append(
            f"turnover {candidate_val.turnover:.2f} vs {champion_val.turnover:.2f}"
        )
    if candidate_train.sharpe < champion_train.sharpe - MAX_TRAIN_SHARPE_DROP:
        reasons.append(
            f"train Sharpe {candidate_train.sharpe:.3f} vs {champion_train.sharpe:.3f}"
        )
    if candidate_val.cagr <= 0.0:
        reasons.append(f"validation CAGR {candidate_val.cagr:.3f}")
    return len(reasons) == 0, reasons


def plateau_ok(center_delta: float, neighbor_deltas: list[float]) -> tuple[bool, str]:
    """Reject a scalar tweak whose neighbors do not keep the gain."""
    if not _ok(center_delta) or center_delta <= 0:
        return False, "center delta is not positive"
    if not neighbor_deltas or not all(_ok(value) for value in neighbor_deltas):
        return False, "neighbor deltas missing"
    middle = float(statistics.median(neighbor_deltas))
    if middle < PLATEAU_KEEP_FRAC * center_delta:
        return False, f"median neighbor delta {middle:.3f} is below half of {center_delta:.3f}"
    worst = min(neighbor_deltas)
    if worst < -PLATEAU_MAX_NEIGHBOR_LOSS:
        return False, f"neighbor delta {worst:.3f} loses more than the plateau band"
    return True, "plateau holds"
