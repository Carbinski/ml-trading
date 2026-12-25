#!/usr/bin/env python3
"""Check that the real backtest engine never earns the signal-day return.

Bound: 1 asset, 4 to 8 sessions, execution_lag in {1, 2, 3}, one decision day
with a +10% close-to-close jump on that day and a flat path afterward.
Also checks that execution_lag < 1 is rejected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "ai-experiments"))

from backtest.engine import run_backtest  # noqa: E402
from backtest.market import Market  # noqa: E402

N_DAYS = range(4, 9)
LAGS = (1, 2, 3)
JUMP = 0.10


class OneDecision:
    name = "one-decision"
    family = "formal"
    params: dict = {}

    def __init__(self, decision_iloc: int) -> None:
        self.decision_iloc = decision_iloc

    def target_weights(self, market: Market) -> pd.DataFrame:
        weights = pd.DataFrame(np.nan, index=market.prices.index, columns=["A"])
        weights.iloc[self.decision_iloc, 0] = 1.0
        return weights


def _market(n_days: int, jump_iloc: int) -> Market:
    index = pd.bdate_range("2020-01-01", periods=n_days)
    prices = [100.0]
    for i in range(1, n_days):
        prev = prices[-1]
        prices.append(prev * (1.0 + JUMP) if i == jump_iloc else prev)
    frame = pd.DataFrame({"A": prices}, index=index)
    cash = pd.Series(100.0, index=index, name="SHY")
    spy = frame["A"].copy()
    spy.name = "SPY"
    return Market(prices=frame, spy=spy, cash=cash, sectors={"A": "Test"})


def _fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def check_lag_rejected() -> None:
    market = _market(5, 2)
    try:
        run_backtest(
            market,
            OneDecision(2),
            stock_cost_bps=0.0,
            cash_cost_bps=0.0,
            execution_lag=0,
        )
    except ValueError as exc:
        if "execution_lag must be >= 1" not in str(exc):
            _fail(f"lag 0 raised the wrong error: {exc}")
        return
    _fail("execution_lag=0 did not raise; the signal close could be earned")


def check_case(n_days: int, lag: int, decision: int) -> None:
    market = _market(n_days, decision)
    result = run_backtest(
        market,
        OneDecision(decision),
        stock_cost_bps=0.0,
        cash_cost_bps=0.0,
        execution_lag=lag,
    )
    held = result.weights["A"]
    net = result.net

    if abs(float(held.iloc[decision])) > 1e-12:
        _fail(
            f"n_days={n_days} lag={lag} decision={decision}: "
            f"held weight on the signal day is {held.iloc[decision]}, expected 0"
        )
    if abs(float(net.iloc[decision])) > 1e-12:
        _fail(
            f"n_days={n_days} lag={lag} decision={decision}: "
            f"signal-day net return is {net.iloc[decision]}, expected 0 "
            f"because the +{JUMP:.0%} jump happened on the signal close"
        )

    first_held = decision + lag
    if first_held < n_days:
        if abs(float(held.iloc[first_held]) - 1.0) > 1e-12:
            _fail(
                f"n_days={n_days} lag={lag} decision={decision}: "
                f"held weight on session {first_held} is {held.iloc[first_held]}, expected 1"
            )
        for later in range(decision + 1, first_held):
            if abs(float(held.iloc[later])) > 1e-12:
                _fail(
                    f"n_days={n_days} lag={lag} decision={decision}: "
                    f"held weight on session {later} is {held.iloc[later]}, expected 0 before the lag elapses"
                )


def main() -> int:
    check_lag_rejected()
    checked = 0
    for n_days in N_DAYS:
        for lag in LAGS:
            last_decision = n_days - lag - 1
            for decision in range(1, last_decision + 1):
                check_case(n_days, lag, decision)
                checked += 1
    print(
        f"PASS: {checked} bounded cases; signal-day return never earned; "
        f"execution_lag < 1 rejected"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
