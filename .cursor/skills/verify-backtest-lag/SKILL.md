---
name: verify-backtest-lag
description: Formally check that the ml-trading momentum backtest engine never earns the signal-day return. Use when changing ai-experiments/backtest/engine.py, execution lag, weight shifting, or any claim that a backtest fill happens after the signal close.
---

# Verify backtest execution lag

Property: a weight written at the close of day t must not earn the close-to-close return of day t.

Harm: if the engine earns the signal day's return, every momentum score in `ai-experiments/` is inflated by lookahead.

This check runs the real `run_backtest` in `ai-experiments/backtest/engine.py`. It does not use a hand model of the engine. Python has no local SMT verifier in this checkout, so the tool is a bounded exhaustive run of generated inputs against the real function.

## Coverage

- Files: `ai-experiments/backtest/engine.py` (`run_backtest`, `_price_returns`)
- Constants: `EXECUTION_LAG` in `ai-experiments/backtest/constants.py` is the default lag; the checker also passes lag 1, 2, and 3
- Last confirmed in sync with commit `a47592ca369c8b5a788b0703f9cf138408d4ce87`

Move the sync commit forward only after confirming that `run_backtest` still shifts target weights by `execution_lag`, forward-fills, and refuses `execution_lag < 1`.

If `engine.py` or `constants.py` changed after that commit, rerun the check before trusting a backtest.

## Bounds and assumptions

- One synthetic asset, cash held at 100, zero trading costs
- 4 to 8 business sessions
- One decision day, weight 1.0, NaN on other days
- A +10% close-to-close jump on the decision day, then a flat price
- `execution_lag` in `{1, 2, 3}`
- Also: `execution_lag=0` must raise `ValueError`

Out of scope: multi-asset books, costs, gross scaling, missing prices, live Yahoo data, strategy signal correctness, and `split_panel` leakage in the logged ML scripts.

A pass covers this bound, not the whole research stack.

## Run

From the repo root:

```bash
.venv/bin/python .cursor/skills/verify-backtest-lag/check_execution_lag.py
```

Exit 0 and a `PASS:` line means every bounded case held. Exit 1 and a `FAIL:` line is a finding. Read the message as a sequence of sessions: the checker names `n_days`, `lag`, `decision`, and the held weight or net return that broke the property.

## Real bug vs modeling error

- Real bug: `run_backtest` holds the new weight on the decision day, or `net` on that day equals the +10% jump, or lag 0 is accepted.
- Modeling error: the checker imported the wrong package, the venv lacks pandas, or `ai-experiments` is not on the path. The script inserts `ai-experiments` itself.

Do not weaken the property to make a failing engine pass. Do not change product code unless the user asks.

## Update when the code changes

If the intended design changes the lag, the fill rule, or the meaning of a decision-day weight, update `check_execution_lag.py` to the new promise, rerun, and only then move the sync commit.

If the change is unrelated, rerun once and leave the property as it is.

## Scratch break used to prove the check

A check that has never failed proves nothing. To re-prove it, temporarily replace

```python
held = target.shift(execution_lag).ffill().fillna(0.0)
```

with

```python
held = target.ffill().fillna(0.0)
```

in `run_backtest`, rerun the checker, confirm it fails on the signal-day return, then restore the shift. Never leave that scratch edit in the tree.
