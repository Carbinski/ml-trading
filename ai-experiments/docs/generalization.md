# Does 12-1 momentum generalize?

The locked-test result on the original 59 names can be a few winners, a survivor list, or a window that liked momentum. This check was fixed before the new returns were scored. It does not pick a new strategy.

## What was frozen

- Rule: `xsmom-12-1-top20`. 12-month return skipping 21 sessions, top 20% equal weight, month-end, one-session lag, long-only, rest in SHY, 5 bp stock / 1 bp SHY.
- New ideas are accepted only by `decide()` on the original train (2006-2014) and validation (2015-2021) windows. The original locked test is not an input. The disjoint book is not an input.
- If an idea had passed, the one with the highest validation active Sharpe would have been scored once on the disjoint book. None passed, so that confirmation was not run.
- The disjoint book is the Wikipedia S&P 500 constituent table fetched for this run, minus the original 59 names and the other share class of a name already in that list (`GOOG`, because `GOOGL` is in the original universe). 443 names downloaded, 0 failures. Prices are Yahoo adjusted closes from 2004-01-02 through the 2026-12-01 session.
- Three views of those names, chosen before the scores:
  - Full history, including the path before the name joined the index.
  - Post-addition: prices before the Wikipedia "Date added" are blanked, then the same past-only fill of at most 5 sessions is applied.
  - Long history: the 326 names whose first valid price is on or before 2005-01-01.
- Two splits of the long-history names, also fixed first: SHA-256 halves, and a median split of total return inside the train window only (names with at least 400 train sessions).
- Twenty random quintiles on the long-history book. Each month draws 20% of the investable names with a seed that does not depend on returns. The comparison is the locked-test selection mean (strategy minus equal weight, annualized).
- The original locked test was already open. It is reread here only to see how much of its profit sits in a few names.

The list is still current members. Names that left the index or delisted are missing. Post-addition removes the pre-index run-up. It is not a point-in-time CRSP universe.

Calling a premium or a selection edge "positive" still requires a monthly t-stat above 2. A smaller t-stat is a positive point estimate.

## New ideas, original validation only

| Idea | Val Sharpe | Val active | Val max DD | Decision |
| --- | --- | --- | --- | --- |
| Champion 12-1 | 1.039 | 0.316 | -0.298 | Kept |
| Sector-neutral 12-1 | 1.048 | 0.167 | -0.300 | Rejected. Active Sharpe fell 0.15. |
| 12-1, flat unless SPY is above its 200-session average | 0.970 | -0.151 | -0.288 | Rejected. Train Sharpe rose to 1.12 and train drawdown shrank to -23%. Validation won 1 of 7 years. |
| 12-1 membership, inverse 63-day vol weights | 0.950 | 0.024 | -0.297 | Rejected. No lift. |
| Nearness to the 12-month high, top 20% | 0.871 | -0.429 | -0.341 | Rejected. No lift. Turnover 15.2 vs 6.0. |

The SPY filter is the overfitting example in this round. It looks like a better strategy on 2006-2014, which contains 2008, and it gives the improvement back in 2015-2021. It was not refined and it was not scored on the locked test.

## Disjoint book, frozen 12-1

| Book | Window | CAGR | Sharpe | Active Sharpe | Max DD | Selection / year | Selection t | Premium t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 443 names, full history | Train | 0.144 | 0.68 | -0.20 | -0.54 | -1.8% | -0.67 | 2.01 |
| 443 names, full history | Validation | 0.196 | 0.95 | 0.11 | -0.37 | +1.0% | 0.30 | 3.02 |
| 443 names, full history | Test | 0.205 | 0.95 | 0.54 | -0.26 | +7.1% | 1.39 | 2.03 |
| 443 names, after index addition | Train | 0.099 | 0.54 | -0.33 | -0.50 | -3.1% | -1.07 | 1.47 |
| 443 names, after index addition | Validation | 0.132 | 0.73 | -0.21 | -0.36 | -1.9% | -0.83 | 2.29 |
| 443 names, after index addition | Test | 0.124 | 0.73 | 0.21 | -0.21 | +2.2% | 0.53 | 1.43 |
| 326 names, listed by 2005 | Train | 0.115 | 0.58 | -0.40 | -0.53 | -3.5% | -1.32 | 1.64 |
| 326 names, listed by 2005 | Validation | 0.159 | 0.83 | -0.12 | -0.35 | -1.1% | -0.52 | 2.70 |
| 326 names, listed by 2005 | Test | 0.155 | 0.83 | 0.34 | -0.21 | +4.1% | 0.88 | 1.66 |

The full-history test looks like the original test: selection about +7% a year, t = 1.39, premium t just over 2. That view includes the run-up before a name joined the index. The largest contributors there are LITE, BE, CVNA, SMCI, APP, and PLTR.

Blanking prices from before the join date cuts the test selection to +2.2% a year (t = 0.53). Train and validation selection on that book are negative. The premium t-stat on the test falls to 1.43. The 200-session-and-older names sit in between: test selection +4.1% a year, t = 0.88, and both earlier windows lose to equal weight.

No disjoint slice has a selection t-stat above 2. The premium t-stat clears 2 on the full-history test and on some earlier windows where selection itself is flat or negative, which is the market premium, not stock picking.

## Is it a handful of names?

On the original 59-name locked test, summed weight times return is concentrated. AVGO, NVDA, AMD, LLY, and META are 62% of that total. The book only holds about twelve names, so five winners carry the result.

On the 326 long-history names the top five are 20% of the same total: WDC, FIX, MU, STX, FLEX. That is less of a five-name story and it is still a cluster, mostly storage, semiconductors, and hardware, in 2022-2026.

Both hash halves of those 326 names have a positive test selection point estimate, and they are not equal: +1.8% a year (t = 0.40) and +6.7% a year (t = 1.20). The median split by 2006-2014 total return also goes the same way later: names that lost in the train window have test selection +5.0% (t = 0.87), and names that won have +4.1% (t = 0.96). The 2022-2026 gap is not confined to the names that had already won.

## Random quintiles

On the long-history book, the real test selection is +4.1% a year. Twenty random quintiles of the same investable names have a median of -0.4% a year. The range is -3.0% to +2.8%. All 20 sit below the real rule.

That says the rank order beat "hold 20% of these names at random" inside 2022-2026. It does not say the average monthly gap is distinguishable from zero: the selection t-stat on the same window is 0.88. The best of the 20 random books was +2.8%, so the gap over the luckiest draw in this small set is about 1.3 percentage points a year. No further seeds were drawn after seeing that.

## What changes

Nothing in the trading rule. The champion stays `xsmom-12-1-top20`. The four new families were tried once, rejected, and not retuned. The disjoint numbers are a check, not a new search window.

The original locked-test premium over cash remains a t-stat of 2.12 on one survivor list, with 62% of the summed profit in five names. The same rule on stocks that were not in that list does not confirm a selection edge, and most of the flattering full-history number disappears once pre-index prices are removed.
