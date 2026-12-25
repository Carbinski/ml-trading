# ml-trading

Learning repo: Yahoo price cache, chronological splits, and logged ML experiments.

This is a learning repo. Nothing here places orders.

## Setup

Python 3.11+. Package metadata lists pandas. Experiment scripts also import numpy, scikit-learn, matplotlib, and yfinance.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install numpy scikit-learn matplotlib yfinance
pytest ai-experiments/tests
```

`tests/` still imports the removed `ml_trading` package, so a bare `pytest` fails at collection.

## Data

Logged runs use a local Yahoo cache in `data/clean-yfinance` (gitignored). Download and clean with the scripts in `src/data/`. Do not commit or redistribute those CSVs.

```bash
python src/data/yfinance_dl_raw.py
python src/data/yfinance_clean.py
```

Details (cache layout, cleaning, leftover ML4T files): [docs/data.md](docs/data.md).

Experiment log: [docs/ml/index.md](docs/ml/index.md).

## Layout

```
src/data/            Yahoo download and clean
src/ml/              logged experiment scripts
src/ml/config.py     symbols, paths, cutoff
docs/ml/             experiment log
ai-experiments/      agent-written momentum backtest
```

## What to work on

Do these in order. Logged signed next-day return models already have holdout R² at or below zero. A deeper model on that same target repeats that result.

1. **SGD logistic, SPY direction.** NumPy log loss. Gradient is `(sigmoid(w·x) - y) x`, with a fixed or decaying step size and L2 as weight decay. Label is the sign of the next-day `Adj Close` return. Features are the stationary columns in `src/ml/regression/ai_scripts/parametric_experiment_common.py`. Cutoff `2024-09-01`. Score accuracy against always-up, and long-or-flat growth of $1 against holding SPY. A scikit-learn `LogisticRegression` fit is a gradient check after the loop has a number.
2. **Same SGD loop, cross-sectional median.** One row per symbol-day. Label is 1 when that name's next-day return beats the same day's median across `STARTING_STOCKS`. Score the equal-weight basket of names predicted to beat the median against the equal-weight basket of all 20.
3. **Linear Q-learning.** Replace the price/SMA bin table with those same stationary features. One weight vector per action. The update is the tabular semi-gradient with the feature vector in place of the one-hot state. Train on dates before the cutoff, act greedy on the test window, and score growth of $1 against holding the stock.
4. **One-hidden-layer net on absolute return.** SGD. Target is the absolute next-day `Adj Close` return. Same split and features as volatility ridge. Beat that run's test micro R² and correlation on a matched window.

The same list is the todo on [docs/ml/index.md](docs/ml/index.md).

## AI experiments

Agent-written research is in [ai-experiments](ai-experiments/README.md), separate from the Yahoo cache and logged ML runs above.

## Split rules

Scripts read CSVs from `data/clean-yfinance` and split on `CUTOFF` in `src/ml/config.py` (`2024-09-01`).

- Dates before the cutoff are train. Dates on or after it are test.
- No shuffle and no k-fold across time.
- Cleaning keeps `Date, Open, High, Low, Close, Volume, Adj Close`, drops rows with missing values, and sorts by date. It does not fill from a later bar.
