# Run the SPY parametric regression

Run the SPY parametric regression lets a user train the logged ridge model on SPY next-day `Adj Close` returns and read train and test metrics from the terminal.

## Sub-features

- `param-load` loads the cleaned Yahoo CSVs for `STARTING_STOCKS`.
- `param-train` fits the SPY ridge model with a chronological cutoff.
- `param-metrics` prints train and test MSE and R².

## How to get to it (user POV)

- Run `python src/ml/regression/parametric-regression.py` from the repo root.

## Driving it with control-ml-trading

Preconditions:

- `control-ml-trading doctor` reports `"ready": true`.
- `data/clean-yfinance/SPY.csv` exists.
- No other verification drive holds the lock.

- **Train and score.** Run `control-ml-trading run --evidence artifacts/<run-id>/run-parametric-regression -- .venv/bin/python src/ml/regression/parametric-regression.py`. Exit code `0`. Stdout contains `Loading data...`, `Training model...`, `Training model summary:`, `Test model summary:`, `MSE:`, and `R^2:`.
- **Confirm the split is the logged one.** The script reads `CUTOFF` from `src/ml/config.py`. The printed test summary is the holdout after that date. Do not treat a missing plot window as a failure: this script sets `display_plots = False`.
- **Proof.** Keep `command.txt`, `stdout.txt`, `stderr.txt`, and `meta.json` under `artifacts/<run-id>/run-parametric-regression/`. The stdout must include both the training summary and the test summary.

## Gotchas

- The script loads every `STARTING_STOCKS` CSV even though it trains on SPY. A missing non-SPY file still fails the run.
- Other regression scripts call `plt.show()`. Keep `MPLBACKEND=Agg` when driving those. This parametric script does not open a window on the default path.
- Printed metrics change if the Yahoo cache or `CUTOFF` changes. Compare against the current cache, not a remembered number from `docs/ml/`.
- Bare `pytest` is not this feature. The root `tests/` tree still imports the removed `ml_trading` package.
