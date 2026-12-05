# AI experiments

This folder is the agent-written research. Loaders, chronological splits, and the logged ML runs stay at the repo root (`src/`, `docs/ml/`, `data/ml4t`, `data/clean-yfinance`). Nothing here places orders.

The folder name has a hyphen, so it is not a Python package. The package inside it is `backtest`. Scripts insert this folder on `sys.path` before they import. Pytest does the same through `pythonpath` in `pyproject.toml`.

```
ai-experiments/
  backtest/          package: data, signals, engine, scoring, CLI
    ideas/           one file per later trial
  tests/             tests for this package only
  docs/              design and the written results
  results/           saved scores and plots (flat files, committed)
  data/              downloaded prices (gitignored)
    backtest-cache/      original 59 names, SPY, SHY
    backtest-holdout/    disjoint S&P names
    backtest-tse/        Nikkei 225 names
    backtest-pit/        point-in-time S&P 500 prices; membership.csv is stored
```

`EXPERIMENT_ROOT` in `backtest/constants.py` is this folder. Caches and result files are resolved from there, so a run does not write into the repo-root `data/` or `results/` trees. `BACKTEST_CACHE` overrides the original-universe cache directory.

## How a run is wired

```
Yahoo chart API
  -> data/backtest-*/{SYMBOL}.csv
  -> Market
  -> strategy.target_weights     month-end weights only
  -> engine                      gross cap, one-session lag, costs, cash sleeve
  -> metrics on train / validation / locked test
  -> accept.py                   replace the champion, or reject the trial
  -> results/*.json and *.png
```

A strategy may use prices through the close of day t. It writes weights on month-end decision days and leaves other days as NaN. The engine shifts those weights by one session before they earn a return. Strategies do not apply that lag, and they do not size above 100% gross.

| Module | Role |
| --- | --- |
| `constants.py` | Universe, costs, windows, acceptance thresholds |
| `data.py` | Download and load the original universe. Past-only 5-day price fill |
| `holdout.py` | Disjoint S&P names. Stored constituent list, separate cache |
| `pit.py` | Same frozen rule on S&P 500 members as of each month-end |
| `tse.py` | Same frozen rule on current Nikkei 225 names, in yen |
| `market.py` | Prices, benchmark, cash, sector labels |
| `signals.py` | Month-ends, investable mask, trailing return, top-fraction weights |
| `strategies.py` | Baseline 12-1 momentum and the equal-weight benchmark |
| `ideas/` | One registered class per trial. `load_ideas()` imports every module |
| `engine.py` | Execution, costs, gross cap, close-to-close returns |
| `metrics.py` | CAGR, Sharpe, drawdown, turnover, active Sharpe, t-stats |
| `score.py` | Window dates, one book versus equal weight, placebo summary |
| `accept.py` | Pre-registered accept or reject rule |
| `serialize.py` | JSON writer. NaN and infinity become null |
| `run.py` | CLI for the original universe |
| `generalize.py` | Score the frozen rule on the disjoint S&P book |
| `continue_search.py` | Later pre-registered rounds on the original validation window |

## Docs and saved output

| File | What it records |
| --- | --- |
| `docs/plan.md` | Design, costs, windows, and the accept/reject rule |
| `docs/results.md` | Original 59 names. Champion stayed `xsmom-12-1-top20` |
| `docs/generalization.md` | Disjoint S&P check. Did not retune |
| `docs/confidence.md` | How much of the champion is a stock-picking edge |
| `docs/tse.md` | Nikkei check, after dropping three broken adjusted joins |
| `docs/pit.md` | Point-in-time S&P 500 check. Did not retune |
| `results/` | The JSON and PNG files those write-ups cite |

## Commands

Run these from the repo root.

```bash
python ai-experiments/backtest/run.py download
python ai-experiments/backtest/run.py backtest
python ai-experiments/backtest/run.py backtest --final
python ai-experiments/backtest/generalize.py
python ai-experiments/backtest/continue_search.py
python ai-experiments/backtest/tse.py
python ai-experiments/backtest/pit.py
python ai-experiments/backtest/pit.py patterns
pytest ai-experiments/tests
```

`backtest` searches on train and validation. `--final` is the locked-test read. `generalize.py`, `continue_search.py`, and `tse.py` do not change the champion.

Price caches stay gitignored. A rerun keeps the stored S&P and Nikkei constituent lists. Pass `refresh=True` to `download_holdout` or `download_tse` to fetch Wikipedia again.
