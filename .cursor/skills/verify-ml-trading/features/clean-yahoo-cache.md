# Clean the Yahoo cache

Clean the Yahoo cache lets a user turn raw Yahoo CSVs into the OHLCV files that logged experiment scripts read.

## Sub-features

- `clean-from-raw` rewrites one cleaned CSV per raw ticker file.
- `clean-columns` keeps `Date, Open, High, Low, Close, Volume, Adj Close`.
- `clean-drop-missing` drops rows with missing values in those columns and does not invent sessions.

## How to get to it (user POV)

- Run `python src/data/yfinance_clean.py` from the repo root after the raw CSVs exist.

## Driving it with control-ml-trading

Preconditions:

- `control-ml-trading doctor` reports `"ready": true`, or at least a present venv and 20 files in `data/raw-yfinance/`.
- `data/raw-yfinance/SPY.csv` exists.
- No other verification drive holds the lock.

- **Checksum before.** Record the current cleaned files. Run `control-ml-trading checksum-clean --evidence artifacts/<run-id>/clean-yahoo-cache/before`. The JSON lists 20 CSV hashes when the cache is already populated.
- **Clean.** Run `control-ml-trading run --evidence artifacts/<run-id>/clean-yahoo-cache/run -- .venv/bin/python src/data/yfinance_clean.py`. Exit code `0`.
- **Confirm stored files.** Run `control-ml-trading checksum-clean --evidence artifacts/<run-id>/clean-yahoo-cache/after`. `SPY.csv` exists, the header contains `Date,Open,High,Low,Close,Volume,Adj Close`, and the file has more than one row.
- **Proof.** Keep the before checksums, the clean command transcript, and the after checksums in `artifacts/<run-id>/clean-yahoo-cache/`.

## Gotchas

- Cleaning writes the shared `data/clean-yfinance/` directory. Do not run it while an experiment is reading those files.
- `yfinance_clean.py` does not create `data/clean-yfinance/` if that directory is missing.
- Download is a different command: `python src/data/yfinance_dl_raw.py`. It skips a ticker when the raw CSV already exists and talks to Yahoo Finance.
- A successful clean does not prove an experiment script can train. Drive [Run the SPY parametric regression](./run-parametric-regression.md) for that.
