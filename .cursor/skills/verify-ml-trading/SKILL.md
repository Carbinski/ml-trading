---
name: verify-ml-trading
description: Drive the ml-trading CLI the way a user does. Use when proving Yahoo cache cleaning, logged ML experiment runs, momentum backtests, or ai-experiments tests against real command output.
---

# Verify ml-trading

This repo is a learning CLI, not a web app. A user runs Python scripts from the repo root. Nothing here places orders. Drive those scripts, capture stdout/stderr/exit codes, and keep the proof after cleanup.

Repo root: the checkout that contains `README.md`, `src/`, and `ai-experiments/`.

Helper: `.cursor/skills/verify-ml-trading/scripts/control-ml-trading`

Evidence lives in `.cursor/skills/verify-ml-trading/artifacts/<run-id>/`. Cleanup never deletes that directory.

Read [features/README.md](features/README.md) before driving. Then follow the matching feature file.

## Launch

There is no long-running server. Launch means the venv and cache are ready for a short-lived command.

From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install numpy scikit-learn matplotlib yfinance
.cursor/skills/verify-ml-trading/scripts/control-ml-trading doctor
```

Ready means `doctor` prints `"ready": true` and exits 0. That requires `.venv/bin/python`, the experiment imports, and all 20 `data/clean-yfinance/{TICKER}.csv` files named in `src/ml/config.py`.

If the clean cache is missing, the user path is:

```bash
.venv/bin/python src/data/yfinance_dl_raw.py
.venv/bin/python src/data/yfinance_clean.py
```

Download talks to Yahoo Finance. Do not download during verification unless the cache is actually missing. Cleaning rewrites the shared `data/clean-yfinance/` files from `data/raw-yfinance/`.

The momentum backtest cache at `ai-experiments/data/backtest-cache/` is a separate Yahoo chart-API cache. Logged ML runs do not use it.

Each drive is one command. There is no process to keep alive. Set `MPLBACKEND=Agg` so scripts that call `plt.show()` do not block. The helper already sets that.

Teardown is `control-ml-trading cleanup`. It releases the drive lock. It does not delete evidence.

Two verification runs cannot share this checkout: `src/data/yfinance_clean.py` and several experiment scripts write shared paths under `data/` and `ai-experiments/results/`. If `doctor` reports `"lock_held": true`, do not drive. Wait, or run `cleanup` only if this run owns the leftover lock.

## Doctor

```bash
.cursor/skills/verify-ml-trading/scripts/control-ml-trading doctor
```

Read-only. Checks the venv interpreter, imports (`pandas`, `numpy`, `sklearn`, `matplotlib`, `yfinance`, `pytest`), the 20 clean CSVs, the SPY header, and whether a drive lock is held. Exit 0 means the instance is worth driving. A missing backtest cache is reported and does not fail doctor; it only blocks the backtest feature.

## Drive

Put the helper on the command line with an evidence directory:

```bash
RUN_ID="$(date +%Y%m%dT%H%M%S)"
EVIDENCE=".cursor/skills/verify-ml-trading/artifacts/$RUN_ID"
.cursor/skills/verify-ml-trading/scripts/control-ml-trading run --evidence "$EVIDENCE/parametric" -- \
  .venv/bin/python src/ml/regression/parametric-regression.py
```

`run` takes the drive lock, executes the command from the repo root, writes `command.txt`, `stdout.txt`, `stderr.txt`, and `meta.json`, then releases the lock.

Use the real user commands from the feature map. Do not import training functions and call them from a one-off snippet when the feature file names a script.

Logged experiment scripts read `data/clean-yfinance`. They do not take a data-dir flag. Do not point them at a copied cache by editing product code.

## Evidence

Proof standards:

- Exercise the real script the README or feature file names.
- Capture the command, stdout, stderr, and exit code.
- For a mutation such as cleaning, also capture a second read-only view: checksums of `data/clean-yfinance/*.csv` after the run, plus a header/row check on `SPY.csv`.
- Do not treat a green pytest run as proof of a CLI feature the map lists separately.
- `display_plots = False` in `src/ml/regression/parametric-regression.py` means that script should exit without opening a window. If a different script would call `plt.show()`, keep `MPLBACKEND=Agg` and record that in the evidence.

Name the feature ID and entry point in the evidence directory, for example `artifacts/<run-id>/run-parametric-regression/`.

## Cleanup

```bash
.cursor/skills/verify-ml-trading/scripts/control-ml-trading cleanup
```

Release the lock. Do not kill processes by name. If this run started a download or training process that is still alive, kill that PID only.

Do not delete `.cursor/skills/verify-ml-trading/artifacts/`. Do not delete the user's Yahoo CSVs. If a verification run wrote scratch files under `/tmp/ml-trading-verify-*`, remove those scratch files only.

After cleanup, confirm the evidence files still exist.

## Helpers

`.cursor/skills/verify-ml-trading/scripts/control-ml-trading` is executable.

```bash
.cursor/skills/verify-ml-trading/scripts/control-ml-trading doctor
.cursor/skills/verify-ml-trading/scripts/control-ml-trading checksum-clean --evidence "$EVIDENCE/clean"
.cursor/skills/verify-ml-trading/scripts/control-ml-trading run --evidence "$EVIDENCE/<feature>" -- <command>
.cursor/skills/verify-ml-trading/scripts/control-ml-trading cleanup
```
