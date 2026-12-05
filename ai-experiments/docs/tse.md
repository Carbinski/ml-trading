# Tokyo check

The frozen US rule, `xsmom-12-1-top20`, scored once on current Nikkei 225 names. Nothing in this run changes the US champion. Membership was the English Wikipedia components list, fixed before any Tokyo return was scored. Yahoo symbols are the JPX code plus `.T`, including the alphanumeric codes. All 225 names downloaded. The calendar is the Nikkei 225 price index through the 2026-11-30 session. That series excludes dividends. Cash is a constant price, so the premium is versus a zero yen return, not a Japanese T-bill. Costs, lag, gross cap, and the month-end rule are the US settings. Windows resolved to the same dates: train 2006-2014, validation 2015-2021, locked test 2022-01-01 through 2026-11-30.

Returns stay in yen. Selection versus equal weight of the same names does not depend on the yen-dollar rate. A US investor's result would also include that rate, which this book does not model.

## Broken adjusted closes

The first pass kept every downloaded series. Equal weight of that book compounded at about 37% a year in 2006-2014, which is not a Nikkei result. Three adjusted closes more than triple in one session and then stay at the new level:

| Symbol | Name | Session | What the adjusted series does |
| --- | --- | --- | --- |
| 9201.T | Japan Airlines | 2012-09-18 | 0.71 to 1,351.89. The relisting is stitched onto the wiped-out quote. |
| 8766.T | Tokio Marine | 2005-09-28 | About 4 to about 47, and the new level persists. |
| 3436.T | SUMCO | 2005-11-16 | About 271 to about 1,443, and the new level persists. |

A continuous Tokyo auction cannot print a one-day triple. Those three series are dropped before the 5-day price fill, and `ai-experiments/backtest/tse.py` was rerun in full. They were not dropped for winning or losing. Two smaller one-day jumps stay in, 2269.T on 2009-03-31 (about +121%) and a one-day round trip in 4188.T in late September 2005. One name at roughly 1/200 of the book cannot produce the train result that forced the repair.

After the drop the book is 222 names. 198 of them have a price on or before 2005-01-01. The Wikipedia list has no date-added column, so that price filter is the stand-in for a name that existed before the train window. The list is still today's members. Delistings are absent. Dropping the Japan Airlines stitch also drops the bankruptcy path that led into the relisting.

## Result

The ranking does not beat equal weight of the same 222 names on the locked test. Selection is +0.3% a year with a monthly t-stat of 0.01. The pre-registered bar is 2. Equal weight had the higher CAGR, the higher Sharpe, and the shallower drawdown.

| Window | Book | CAGR | Sharpe | Active Sharpe | Max DD | Premium t | Selection t |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 12-1 | 0.033 | 0.255 | -0.181 | -0.631 | 0.76 | -0.65 |
| Train | Equal weight | 0.053 | 0.331 |  | -0.582 | 1.04 |  |
| Validation | 12-1 | 0.137 | 0.710 | 0.279 | -0.326 | 2.13 | 0.78 |
| Validation | Equal weight | 0.106 | 0.594 |  | -0.358 | 1.61 |  |
| Test | 12-1 | 0.199 | 0.799 | 0.018 | -0.386 | 2.28 | 0.01 |
| Test | Equal weight | 0.219 | 1.121 |  | -0.226 | 3.77 |  |

Active Sharpe is the Sharpe of daily strategy minus equal weight. Premium t is the t-stat of monthly strategy minus a zero yen return. Selection t is the t-stat of monthly strategy minus equal weight. A premium t above 2 on the test means the book beat cash at a zero rate. Equal weight's premium t is 3.77, so holding every name did that by more. Once Japanese short rates left zero, a zero-yen hurdle overstates the gap versus a T-bill. Selection does not use the cash series.

Beta of the 12-1 book to the Nikkei price index on the test is 1.03, and the annualized alpha against that price index is about 0.029. The index excludes dividends, so that alpha is not the gap versus a total-return benchmark. Equal weight's test CAGR, 0.219, sits above the price index for the same reason.

Year path on the locked test. Figures are total return for the year. 2026 runs through the Nov 30 session only.

| Year | 12-1 | Equal weight |
| --- | --- | --- |
| 2022 | +3.8% | +4.7% |
| 2023 | +27.7% | +28.4% |
| 2024 | +32.5% | +20.5% |
| 2025 | +34.8% | +30.9% |
| 2026 through Nov 30 | +0.2% | +20.9% |

The momentum book led in 2024 and 2025 and gave the lead back in 2026. On the 198 names with a price by 2005, growth of 1 yen over the locked test is in `ai-experiments/results/tse-long-history.png`. The 12-1 line finishes below equal weight.

Train selection was -1.9% a year (t = -0.65), with a -63% drawdown. 2008 was -37% for the strategy and -40% for equal weight. Validation selection was +3.0% a year (t = 0.78). The sign does not hold across the three windows, and no window clears t = 2.

Test turnover was 5.97, in line with the US book. The top five names by summed holding-weight times return are 23% of that sum: 5803 Fujikura (nonferrous metals), 6857 Advantest (electric machinery), 7011 Mitsubishi Heavy Industries (machinery), 6146 Disco (precision instruments), and 7013 IHI (machinery). Less concentrated than the original US test, where five names were 62%, and still one industrial and electronics cycle.

## Names with a price by 2005

Same rule, restricted to the 198 names with a price on or before 2005-01-01.

| Window | 12-1 CAGR | 12-1 Sharpe | Selection | Selection t | Equal-weight CAGR | Equal-weight Sharpe |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 0.025 | 0.224 | -2.5%/year | -0.83 | 0.051 | 0.324 |
| Validation | 0.112 | 0.608 | +1.6%/year | 0.42 | 0.095 | 0.542 |
| Test | 0.199 | 0.798 | +0.7%/year | 0.09 | 0.214 | 1.095 |

Twenty random quintiles on this long-history book, same construction and seeds as the US check, scored on the locked test only. The real rule's selection was +0.7% a year. The random median was -0.3% a year. Sixteen of the twenty finished below the real rule. The best random book was +2.1% a year and beat the rule. On the US long-history names, every one of those twenty finished below the rule. That US result does not repeat here.

## What this says

The frozen ranking did not show a stock-picking edge in yen on this list. On the locked window it behaved like a long Japanese equity sleeve: it beat a zero cash return because the names went up, and it did not beat holding those names in equal weight. The US champion stays `xsmom-12-1-top20` on the original 59 names. This run was not used to retune it.
