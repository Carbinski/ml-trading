# ml-trading verification map

This directory is the maintained source for verifying the user-facing behavior of ml-trading. Read the index before driving, then use the matching feature file as the recipe.

## Baseline preconditions

- Work from the repo root that contains `README.md` and `src/ml/config.py`.
- Use `.venv/bin/python`.
- `data/clean-yfinance/` contains the 20 `STARTING_STOCKS` CSVs.
- Run `control-ml-trading doctor` and require `"ready": true`.
- Never drive a checkout whose drive lock is held by another run.
- Logged ML scripts share `data/clean-yfinance/`. Cleaning rewrites that directory. Do not start a second clean or download against the same checkout.

## Driving conventions

- Start every recipe from the baseline state unless its preconditions say otherwise.
- Run commands through `control-ml-trading run --evidence <dir> -- <command>`.
- Treat every command as literal. Keep flags unchanged.
- Capture stdout, stderr, and exit code for every drive.
- Restore nothing in the Yahoo cache unless a recipe mutated it and the user asked to undo that mutation. Cleaning is deterministic from the raw CSVs.
- Do not remove proof artifacts during cleanup.

## Proof and skip reporting

- Capture the user command and the resulting files or printed metrics, not only a final success line.
- CLI proof includes the command, stdout, stderr, and exit code.
- Mutation proof includes a read-only second view of the stored CSVs.
- Record the feature ID and entry point used with every artifact.
- Report an unreachable path with the attempted command and the unmet precondition.
- Do not report a skipped entry point as verified through a different path.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior. It then uses exactly four H2 sections in this order.

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user entry point.
3. `Driving it with control-ml-trading` starts with `Preconditions:` and uses labeled bullets that pair each user action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

Keep implementation details out of the map. Name only user paths, stable handles, required state, commands, and observable proof.

## Features

- [Clean the Yahoo cache](./clean-yahoo-cache.md) covers rewriting `data/clean-yfinance` from the raw download.
- [Run the SPY parametric regression](./run-parametric-regression.md) covers the logged SPY next-day return script and its printed metrics.
- [Run the momentum backtest](./run-momentum-backtest.md) covers the original-universe backtest CLI on train and validation.
- [Run AI experiment tests](./run-ai-experiment-tests.md) covers `pytest ai-experiments/tests`.
