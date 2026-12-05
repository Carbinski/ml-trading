# Stock backtest results

Sample: Yahoo adjusted closes, 2004-01-02 through the 2026-12-01 session. 59 liquid US names in `ai-experiments/backtest/constants.py`, plus SPY and SHY. The name list is today's survivors. Delistings are absent, so absolute returns are biased up. Selection versus the equal-weight book of the same names is the fairer comparison, and it does not remove every delisting bias.

Costs: 5 bps per dollar of stock notional, 1 bp for SHY. Gross exposure at most 1. Signal at the close earns the next session. Windows were fixed before the runs: train 2006-2014, validation 2015-2021, locked test 2022-01-01 onward.

## Champion

Nothing replaced `xsmom-12-1-top20`. It holds the equal-weight top quintile of the 12-1 return (`price[t-21] / price[t-252] - 1`) and parks the rest in SHY. How much of this is a repeatable edge is in `ai-experiments/docs/confidence.md`: low confidence on selection, modest confidence that the book beats cash because it is long stocks.

| Window | Book | CAGR | Sharpe | Active Sharpe | Max DD | Premium t | Selection t |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 12-1 top quintile | 0.114 | 0.592 | -0.257 | -0.484 | 1.62 | -0.85 |
| Train | Equal weight | 0.146 | 0.725 |  | -0.487 | 2.24 |  |
| Train | SPY | 0.079 | 0.466 |  | -0.552 | 1.20 |  |
| Validation | 12-1 top quintile | 0.241 | 1.039 | 0.316 | -0.298 | 3.36 | 0.99 |
| Validation | Equal weight | 0.208 | 1.127 |  | -0.328 | 3.37 |  |
| Validation | SPY | 0.148 | 0.872 |  | -0.337 | 2.43 |  |
| Test | 12-1 top quintile | 0.221 | 1.000 | 0.595 | -0.244 | 2.12 | 1.29 |
| Test | Equal weight | 0.131 | 0.862 |  | -0.244 | 1.73 |  |
| Test | SPY | 0.109 | 0.676 |  | -0.245 | 1.40 |  |

Active Sharpe is the Sharpe of daily strategy minus equal weight. Premium t is the t-stat of monthly strategy minus SHY. Selection t is the t-stat of monthly strategy minus equal weight. The pre-registered bar for calling EV positive on the locked test is a monthly t-stat above 2.

On the locked test the premium over SHY clears that bar (t = 2.12). Selection versus equal weight does not (t = 1.29). Excess versus SPY, which was not the acceptance statistic, has a monthly t-stat of 1.77 and an annualized mean of about 0.107. Those are positive point estimates on one five-year window, not a confirmed selection edge.

The test profit is concentrated. AVGO, NVDA, AMD, LLY, and META are 62% of summed holding-weight times return. A later check on 443 current S&P names outside this list, written up in `ai-experiments/docs/generalization.md`, does not confirm the selection gap. After blanking prices from before each name joined the index, test selection is +2.2% a year with a monthly t-stat of 0.53.

Train selection was negative: the same rule lost to equal weight in 2006-2014, including a -48% drawdown. Validation CAGR beat equal weight (0.241 vs 0.208) while validation Sharpe did not (1.039 vs 1.127). The locked-test path was lumpy: about flat in 2022 (-0.8% vs SPY -18.2%), then 2023 +33.0%, 2024 +44.6%, 2025 +16.5% (behind equal weight's +20.3%), and 2026 through Dec 1 +19.7% after a mid-year spike and giveback. Growth of $1 ended near 2.66, versus 1.83 for equal weight and 1.66 for SPY. Max drawdown on the test matched SPY, near -24%.

Test turnover was 5.46 (sum of absolute weight changes, annualized). Cost drag was 0.27 percentage points of CAGR. At 0, 10, and 20 bps of stock cost the test CAGR was 0.225, 0.218, and 0.211. The point estimate is not a cost artifact at retail-sized spreads. It is sensitive to which names stayed listed.

## Search

Six single-change trials, two rounds, validation only. A change had to lift validation Sharpe or active Sharpe by at least 0.05, win a strict majority of validation years, and stay inside the drawdown, turnover, and train-Sharpe bands in `accept.py`. The locked test was not an input.

| Trial | Role | Val Sharpe | Val active | Val max DD | Result |
| --- | --- | --- | --- | --- | --- |
| Vol target 15% | exploit | 0.943 | -0.379 | -0.251 | Rejected. No lift. Train Sharpe rose to 0.831. |
| 6-9-12 rank blend | exploit | 1.060 | 0.393 | -0.341 | Rejected. Active Sharpe rose 0.077. Drawdown was 4.3 points worse. |
| Residual 12-1 | explore | 1.047 | 0.301 | -0.293 | Rejected. No validation lift. Train active Sharpe rose from -0.257 to 0.326. |
| 1-month reversal | explore | 0.946 | 0.114 | -0.415 | Rejected. Turnover 18.97. |
| Low vol, 63 days | explore | 0.994 | -0.640 | -0.280 | Rejected. No lift. |
| Absolute filter vs SHY | explore | 1.039 | 0.316 | -0.298 | Rejected. Validation weights matched the baseline. |

The stop rule fired after two empty rounds, with two exploit families and four explore families tried. The champion stayed the pre-registered rule, so this test read is not the maximum of seven backtests. Rejected trials were not scored on the locked test.

A later round, judged on the same validation rule and not used to reopen the search, tried sector-neutral ranks, a 200-session SPY filter, inverse-volatility weights, and a near-high signal. All four were rejected. The SPY filter raised train Sharpe from 0.59 to 1.12 and then lost validation (Sharpe 0.97, active Sharpe -0.15, one validation year won). Details and the disjoint-universe scores are in `ai-experiments/docs/generalization.md`.

The search was then asked to continue. Two more rounds were written down before they were scored. Rejected families were not retried. The same acceptance rule was used. The locked test was not an input. Both rounds accepted nothing, so the champion is unchanged and nothing from these rounds was confirmed on the disjoint book.

| Trial | Val Sharpe | Val active | Val max DD | Result |
| --- | --- | --- | --- | --- |
| 12-1 only when dispersion is high | 0.760 | -0.450 | -0.231 | Rejected. No lift. Won no validation year. |
| 36-month losers, skipping the last year | 0.755 | -0.603 | -0.362 | Rejected. No lift. Drawdown worse. |
| Lowest 21-day maximum daily return | 1.039 | -0.527 | -0.261 | Rejected. Sharpe unchanged, active Sharpe fell. Turnover 15.5. |
| Same-calendar-month return | 0.948 | 0.039 | -0.335 | Rejected. No lift. Turnover 19.2. Train Sharpe fell to 0.40. |
| 6-1 momentum, top quintile | 1.173 | 0.579 | -0.352 | Rejected. Sharpe rose 0.13 and active Sharpe rose 0.26. Drawdown was 5.4 points worse, and it beat the champion in 3 of 7 years. |
| 12-1, cash through January | 0.985 | 0.127 | -0.298 | Rejected. No lift. |

The 6-1 trial is the closest result in the whole search. Its validation CAGR was 0.278 against the champion's 0.241, and its turnover, 8.19, was inside the 1.5x band. The plateau neighbors were not scored, because `decide()` had already failed. It was not read on the locked test. Shortening the formation window raised the validation objective and deepened the crash, which is the constraint the rule exists to catch.

A shock to prices on and after 2018-01-01 left every strategy's earlier target weights unchanged.

## Tokyo

The frozen rule was scored once on current Nikkei 225 names, in yen, and was not used to change the champion. Write-up: `ai-experiments/docs/tse.md`. After dropping three adjusted series that more than triple in one day, locked-test selection versus equal weight is +0.3% a year (t = 0.01). Equal weight had the higher CAGR (0.219 vs 0.199), the higher Sharpe (1.12 vs 0.80), and the shallower drawdown (-23% vs -39%).

## Paper trading spec

Freeze `xsmom-12-1-top20`: same 59 names, 12-1 skip, top 20% equal weight, monthly, long-only, residual in SHY, one-session lag, no leverage. Do not refit on the 2022-2026 path and do not promote a rejected trial after seeing it. The next run is a new sample. This backtest does not justify sizing it as a confirmed selection edge, and the disjoint-universe check did not supply that confirmation. Budget for a drawdown at least as large as the train window (-48%) even though the locked test drawdown was -24%.
