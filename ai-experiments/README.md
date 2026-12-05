# AI experiments

This folder is the agent-written research. It is separate from the loaders and logged ML runs in the rest of the repo.

## Stock backtest

Long-only 12-1 momentum, research only. No broker and no orders. Design and the accept/reject rule are in [docs/plan.md](docs/plan.md). Results are in [docs/results.md](docs/results.md).

```bash
python ai-experiments/backtest/run.py download
python ai-experiments/backtest/run.py backtest
python ai-experiments/backtest/run.py backtest --final
python ai-experiments/backtest/generalize.py
python ai-experiments/backtest/continue_search.py
python ai-experiments/backtest/tse.py
pytest ai-experiments/tests
```

Price caches stay in `ai-experiments/data/` and are gitignored. A rerun keeps the stored S&P and Nikkei constituent lists. Pass `refresh=True` to `download_holdout` or `download_tse` to fetch Wikipedia again.
