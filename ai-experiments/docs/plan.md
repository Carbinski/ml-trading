# Stock backtest: design

Research backtest only. No broker, no orders, no paper-trading loop in this round. A later run can paper trade one frozen spec.

The question is whether a pre-registered stock ranking rule has positive expected value after costs on liquid US names, judged out of sample. "EV positive" means two separate statements:

- Premium EV: average return above cash is positive.
- Selection EV: average return above the equal-weight book of the same names, after the same costs, is positive.

Buy-and-hold already has a historical premium EV. The algorithm is only interesting when selection EV is positive. The search optimizes that, with a drawdown and turnover constraint. The locked test is the only window used to make the EV claim. Validation chooses changes. Train checks that a change did not only fit the validation years.

## Why this shape

Logged next-day return models in this repo have holdout R² at or below zero. A faster model of that same target repeats a coin flip and loses to costs.

The baseline is the classic 12-1 cross-sectional momentum rule (Jegadeesh and Titman): rank names by the return from 12 months ago to 1 month ago, hold the top quintile, rebalance monthly. The skip month avoids the short-term reversal that sits inside a 12-month return. The book is long-only, gross exposure at most 1, rest in short Treasuries (SHY). That is a book a later paper-trading run can actually hold.

## Architecture

```
Yahoo chart API
    -> ai-experiments/data/backtest-cache/{SYMBOL}.csv   (gitignored)
    -> Market (prices, SPY, SHY, sector labels)
    -> Strategy.target_weights(market)     decision-day weights only
    -> engine: cap gross, lag 1 session, costs, SHY sleeve
    -> metrics on train / validation
    -> accept.py vs the current champion
    -> locked test once, at the end
```

Modules:

| Piece | Role |
| --- | --- |
| `ai-experiments/backtest/constants.py` | Universe, costs, windows, acceptance numbers |
| `ai-experiments/backtest/data.py` | Download and load. Past-only 5-day price fill |
| `ai-experiments/backtest/signals.py` | Month-ends, investable mask, momentum, top-fraction weights |
| `ai-experiments/backtest/strategies.py` | Baseline momentum and equal-weight benchmark |
| `ai-experiments/backtest/engine.py` | Execution, costs, gross cap |
| `ai-experiments/backtest/metrics.py` | CAGR, Sharpe, drawdown, turnover, active Sharpe |
| `ai-experiments/backtest/accept.py` | Pre-registered accept / reject rule |
| `ai-experiments/backtest/ideas/` | One file per later improvement |
| `ai-experiments/backtest/run.py` | CLI |

Strategy contract: `target_weights` may use prices through the close of day t. It writes weights on month-end decision days and NaN elsewhere. The engine shifts those weights by one session before they earn a return, then forward-fills until the next decision. Strategies do not shift for execution and do not size above 100% gross. The engine scales any excess down to `MAX_GROSS = 1` and clips negative weights to zero (long-only book).

Calendar is SPY sessions. A name is investable when at least 80% of the last 252 sessions have a price. The momentum book and the equal-weight benchmark use that same mask, so the active return is about ranking, not about listing age.

## Baseline

- Signal: `price[t-21] / price[t-252] - 1`
- Hold the top 20% by that signal, equal weight
- Monthly, long-only, unallocated weight in SHY
- Stock cost 5 bps per dollar of notional traded (`sum |Δw| * 5 bps`, which charges both the buy and the sell)
- SHY cost 1 bp per dollar traded
- Execution at the signal close (weight known at t earns the return from t to t+1)

Neighboring settings (shorter lookback, other quintiles) are a sensitivity check after a champion is frozen. They are not a grid search that silently replaces the baseline.

## Data

Universe is a fixed list of liquid US names across sectors in `constants.py`, plus SPY as the market benchmark and SHY as cash. Labels are a coarse static map for later sector caps, not official GICS.

This list is today's survivors. Names that delisted never enter the file, so absolute returns are biased upward. Selection EV versus equal weight of the same list removes the "these companies won" level, and it does not remove every delisting bias. The report states that bias next to the numbers. Prices are split- and dividend-adjusted closes.

If the cache starts late, `resolve_windows` splits the post-warmup sample 50/30/20 by date. That uses only the first and last timestamps.

Preferred windows, end exclusive, fixed before any strategy result:

| Window | Dates | Use |
| --- | --- | --- |
| Train | 2006-01-01 to 2015-01-01 | Stability check |
| Validation | 2015-01-01 to 2022-01-01 | Accept or reject a change |
| Test | 2022-01-01 onward | One final read |

## Acceptance

A trial is one change. It replaces the champion only when every line below is true on the stored metrics. Thresholds live in `constants.py` and are not retuned after seeing results.

1. Validation Sharpe rises by at least 0.05, or validation active Sharpe versus the costed equal-weight book rises by at least 0.05.
2. The other of those two does not fall by more than 0.02.
3. The change beats the champion on calendar-year total return in a strict majority of validation years.
4. Validation max drawdown is not more than 2 percentage points worse.
5. Validation annual two-way stock turnover is at most 1.5 times the champion.
6. Train Sharpe does not fall by more than 0.10.
7. Validation CAGR stays positive.

A scalar refinement also has to clear a plateau check: the median neighbor keeps at least half the validation objective gain, and no neighbor loses more than 0.02 on that objective. An isolated spike is rejected and the parent stays.

Active Sharpe is the Sharpe ratio of daily (strategy net minus equal-weight net), annualized with 252, cash rate zero. It is an active-return Sharpe, not a beta-adjusted information ratio. Beta and alpha versus the equal-weight book and versus SPY are reported and are not acceptance inputs.

## Explore versus exploit

Each trial has one family tag. A family is tried at most twice: the first version, and one refinement only if the first was accepted.

- Exploit: same signal family as the champion, one mechanical change (volatility scale, rebalance band, horizon blend, weighting).
- Explore: a different signal family (residual momentum, reversal sleeve, trend filter, sector cap, absolute-momentum filter, inverse-volatility weights).

Each round launches three trials. The first round is two exploits and one explore. After an acceptance, the next round is one refinement of that family and two untried explores. After a rejection, that family is not retried with a smaller tweak. That is the local-maximum guard: failed neighborhoods are left, and untried families still get a turn.

Stop when any of these is true:

- Two rounds in a row accept nothing, and at least two exploit families and three explore families have been tried.
- Four rounds have run.
- Ten trials have run.

The locked test is not an input to any of the above.

## Reporting the claim

On the locked test, for the original baseline and the final champion, report premium mean, selection mean, monthly t-stats, CAGR, Sharpe, max drawdown, and turnover, next to equal weight and SPY. Describe premium EV as positive on that window only when the monthly t-stat of strategy minus SHY is above 2. Describe selection EV as positive only when the monthly t-stat of strategy minus equal weight is above 2. A positive point estimate with a smaller t-stat is a positive point estimate, not a confirmed edge. One historical window is not a future trading guarantee.

Trial count is part of the result. Validation-maximized Sharpe is biased upward by the number of tries. The locked test is the confirmation read.

## How to run

```bash
python ai-experiments/backtest/run.py download
python ai-experiments/backtest/run.py backtest
python ai-experiments/backtest/run.py backtest --strategy <idea-name>
python ai-experiments/backtest/run.py backtest --final
```

`BACKTEST_CACHE` overrides the cache directory. `--final` is the locked-test read. Search rounds do not pass it.

## Generalization round

The 59-name result is one survivor list. A later check, fixed before looking at the new names' returns:

- Pull the current Wikipedia S&P 500 table and drop the original 59 names, plus the other share class where one is already in that list (GOOG next to GOOGL). A rerun uses the stored manifest in `ai-experiments/data/backtest-holdout`. `download_holdout(refresh=True)` fetches the page again.
- Score the frozen 12-1 rule on that book. Also score a post-addition version that blanks prices from before the Wikipedia join date, a hash split of the long-history names, a split by train-window total return, and 20 random-quintile placebos.
- New ideas (sector-neutral ranks, a 200-session SPY filter, inverse-vol weights, nearness to the 12-month high) are accepted or rejected on the original train and validation windows only. The disjoint book confirms at most one accepted idea, once.

## Continuation after the stop

The pre-registered stop already fired, and the disjoint-universe check did not confirm selection. This continuation exists because the search was asked to keep going. It does not move the windows, the costs, or the acceptance thresholds.

Rejected families stay rejected: `vol_target`, `ensemble_horizon`, `residual_momentum`, `reversal`, `low_vol`, `absolute_momentum`, `sector_neutral`, `spy_trend`, `inv_vol`, `near_high`.

Round A, fixed before any of these returns are scored:

1. `dispersion_timing`. Same 12-1 book, held only when today's cross-sectional standard deviation of eligible 12-1 signals is strictly above the median of the previous 36 month-end dispersions. Need 24 prior dispersions and at least 8 eligible names. Otherwise that month is cash.
2. `long_term_reversal`. Bottom quintile of the return from 48 months ago to 12 months ago (1008 sessions, skip 252). That is a 36-month formation that excludes the last year.
3. `max_effect`. Bottom quintile of each name's maximum daily return over the last 21 sessions.

Round B runs only if round A accepts nothing. Also fixed now, so round A results do not choose these designs:

1. `seasonal`. Top quintile of the average same-calendar-month return at lags of 12, 24, and 36 months. A name needs all three lags.
2. `xsmom_lookback`. Scalar refinement of the champion. Center is 6-1 (126 sessions, skip 21), with the investable mask still at 252 sessions. It must pass `decide()` and the plateau check. Neighbors are 3-1 (63, skip 21) and 9-1 (189, skip 21). Neighbors are scored only if the center passes `decide()`, and they cannot become the champion on their own. If both Sharpe and active Sharpe clear the lift, the plateau objective is active Sharpe.
3. `skip_january`. Champion weights, except the December month-end decision is cash, so the lagged book is out of winners through January.

Stop this continuation when both rounds accept nothing, or when one idea is accepted. If several ideas pass, keep the one with the highest validation active Sharpe. That one idea is confirmed once on the disjoint long-history book and the post-addition book. Those numbers do not change parameters and do not start another round.

## Tokyo check

Fixed before any Tokyo return is scored. The US champion is not changed by this run.

- Universe: current Nikkei 225 members from the English Wikipedia components list. The Yahoo symbol is the JPX code plus `.T`, including the alphanumeric codes. A failed download is counted and dropped. Returns do not decide membership. A rerun uses the stored manifest in `ai-experiments/data/backtest-tse`. `download_tse(refresh=True)` fetches the page again.
- Rule: `xsmom-12-1-top20`, same costs, lag, gross cap, and month-end schedule.
- Calendar: the Nikkei 225 price index. It does not include dividends. Selection is versus equal weight of the same names. A comparison with the price index is not a total-return comparison and is not the US SPY gap.
- Cash: a constant price. The premium is versus a zero yen return, not versus a Japanese T-bill fund.
- Windows: `resolve_windows` on that calendar. If the history covers the preferred dates, the dates are the US dates.
- Second book: members whose first valid price is on or before 2005-01-01.
- Twenty random quintiles on that long-history book, same construction as the US check.
- No retune, and no new idea is accepted from Tokyo.
- Data repair, applied after the first pass and before the numbers in `ai-experiments/docs/tse.md`: a series whose adjusted close more than triples in one session is dropped. A continuous Nikkei auction cannot print that. The first pass kept those joins and is not the reported result. Names are not dropped for winning or losing.

## Out of scope here

Paper trading, shorting, leverage above 1, intraday execution, and refitting after the locked test is opened.
