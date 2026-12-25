# Run AI experiment tests

Run AI experiment tests lets a user check the momentum backtest package with the pytest path the README names.

## Sub-features

- `tests-ai` runs `ai-experiments/tests`.
- `tests-lag` includes the execution-lag check that a signal day is not earned.

## How to get to it (user POV)

- Run `pytest ai-experiments/tests` from the repo root.
- The README also says a bare `pytest` fails at collection because `tests/` still imports the removed `ml_trading` package.

## Driving it with control-ml-trading

Preconditions:

- `control-ml-trading doctor` reports `"ready": true`.
- No other verification drive holds the lock.

- **Run the named suite.** Run `control-ml-trading run --evidence artifacts/<run-id>/run-ai-experiment-tests -- .venv/bin/python -m pytest ai-experiments/tests`. Exit code `0`. Stdout contains `passed`.
- **Proof.** Keep the pytest transcript. A passing suite does not replace driving [Run the momentum backtest](./run-momentum-backtest.md) when the change is about CLI scores or plots.

## Gotchas

- Do not run bare `pytest` as this feature. Collection fails on `tests/test_loader.py` and related modules that import `ml_trading`.
- These tests use synthetic prices. They do not prove the Yahoo caches are present.
- `pyproject.toml` sets `testpaths` to both `tests` and `ai-experiments/tests`. The user path that currently works is `pytest ai-experiments/tests`.
