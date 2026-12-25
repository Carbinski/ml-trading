# Data: Yahoo cache for logged experiments

Logged ML runs read daily bars from `data/clean-yfinance`. Download and clean scripts live in `src/data/`. Paths, symbols, and the split date live in `src/ml/config.py`.

Do not commit or redistribute the Yahoo CSVs.

## Cache layout

| Path | Contents |
| --- | --- |
| `data/raw-yfinance/` | Yahoo download, gitignored. Extra columns such as dividends, splits, and `Repaired?` stay in these files |
| `data/clean-yfinance/` | Cleaned OHLCV used by experiment scripts, gitignored |
| `src/ml/config.py` | `RAW_DIR`, `CLEAN_DIR`, `STARTING_STOCKS`, `CUTOFF`, `PERIOD` |

`STARTING_STOCKS` is SPY plus 19 names: AAPL, MSFT, GOOG, AMZN, META, NVDA, IBM, JPM, XOM, KO, PG, UNH, JNJ, CAT, UNP, V, NEE, LIN, PLD.

The local cache used by the logged runs has 20 CSVs. Nineteen names run 2016-09-01 through 2026-08-31 (2512 rows). SPY runs 2001-09-04 through 2026-09-01 (6285 rows). `PERIOD` in config is `"10y"`. The download script skips a ticker when `data/raw-yfinance/{TICKER}.csv` already exists, so a longer SPY file stays until that raw CSV is deleted.

## Download and clean

```bash
python src/data/yfinance_dl_raw.py
python src/data/yfinance_clean.py
```

`yfinance_dl_raw.py` downloads each `STARTING_STOCKS` ticker with `auto_adjust=False` and `repair=True`, then writes `data/raw-yfinance/{TICKER}.csv`.

`yfinance_clean.py` keeps `Date, Open, High, Low, Close, Volume, Adj Close`, drops rows with any missing value in those columns, parses `Date`, and sorts ascending. It writes `data/clean-yfinance/{TICKER}.csv`.

There is no shared loader package. Experiment scripts read the cleaned CSVs themselves.

## Split

`CUTOFF` is `2024-09-01`. Rows with `Date < CUTOFF` are train. Rows with `Date >= CUTOFF` are test. Splits are chronological. No shuffle and no k-fold across time.

Volatility ridge uses a later test start, `2025-09-01`, and treats `2024-09-01` as a validation cutoff. That window is recorded on the method page.

## Fill and cleaning rules

- Cleaning drops incomplete rows. It does not invent sessions.
- Do not backward-fill or interpolate. That would copy a later price onto an earlier date.
- Same-day prices used as features for a next-day return from those prices are flagged on the method pages when they apply.

## AI experiment caches

The momentum backtest in `ai-experiments/` keeps its own Yahoo chart-API caches under `ai-experiments/data/`. Those files are gitignored except `backtest-pit/membership.csv`. See [ai-experiments/README.md](../ai-experiments/README.md).

## Leftover ML4T files

Phase 1 used a stale Udacity / Georgia Tech homework dump mirrored at [JeffreyJackovich/machine-learning-for-trading](https://github.com/JeffreyJackovich/machine-learning-for-trading/tree/master/Part%201-manipulating_financial_data_in_python/data) (pinned commit `08763f80649604158040dd1559925b3b90c97d32`). The `ml_trading` fetch and loader package was removed on 2026-08-31.

A local copy may still sit in `data/ml4t/` (gitignored). `tests/fixtures/ml4t/` still holds a tiny SPY / FAKE1 / FAKE2 excerpt. Current experiment scripts do not read those files. The old dump ends in 2012 and is not the data behind the logged runs.
