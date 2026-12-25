# Run the momentum backtest

Run the momentum backtest lets a user score the original-universe 12-1 momentum rule on train and validation and write a JSON score plus a validation plot.

## Sub-features

- `bt-download` fills `ai-experiments/data/backtest-cache/` from the Yahoo chart API.
- `bt-score` runs `xsmom-12-1-top20` on train and validation.
- `bt-final` adds the locked test window when the user passes `--final`.

## How to get to it (user POV)

- Run `python ai-experiments/backtest/run.py download` from the repo root.
- Run `python ai-experiments/backtest/run.py backtest` from the repo root.
- Run `python ai-experiments/backtest/run.py backtest --final` for the locked-test read.

## Driving it with control-ml-trading

Preconditions:

- `.venv/bin/python` can import the backtest dependencies.
- For `backtest`, `ai-experiments/data/backtest-cache/` contains the original-universe CSVs. `doctor` lists those files under `backtest_cache_csvs`.
- Write verification output to a scratch directory with `--out`, not over committed `ai-experiments/results/` files, unless the user asked to refresh those results.
- No other verification drive holds the lock.

- **Download if needed.** If the cache is empty, run `control-ml-trading run --evidence artifacts/<run-id>/run-momentum-backtest/download -- .venv/bin/python ai-experiments/backtest/run.py download`. Exit code `0`. This talks to Yahoo Finance.
- **Score validation.** Run `control-ml-trading run --evidence artifacts/<run-id>/run-momentum-backtest/score -- .venv/bin/python ai-experiments/backtest/run.py backtest --out /tmp/ml-trading-verify-<run-id>/backtest`. Exit code `0`. Stdout contains `windows`, `xsmom-12-1-top20`, a `train` row, a `validation` row, and `wrote`.
- **Confirm files.** `/tmp/ml-trading-verify-<run-id>/backtest/xsmom-12-1-top20_score.json` and `xsmom-12-1-top20_validation.png` exist. The JSON `include_test` field is false.
- **Proof.** Copy the JSON and PNG into `artifacts/<run-id>/run-momentum-backtest/` along with the command transcript. Then delete `/tmp/ml-trading-verify-<run-id>/`.

## Gotchas

- `backtest` without `--final` must not print a `test` window. If it does, the locked-test read leaked into a search run.
- `--final` is a different user path. Do not treat a validation score as proof of the locked test.
- `BACKTEST_CACHE` overrides the cache directory. Leave it unset unless the recipe isolates a disposable cache.
- Default `--out` is `ai-experiments/results/`, which holds committed score files. Verification should pass `--out` to a scratch directory.
