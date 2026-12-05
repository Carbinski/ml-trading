# Point-in-time S&P 500

The original 59 names, and the disjoint holdout, are today's listings. A name that left the index or stopped trading never enters those files. This run asks what the frozen 12-1 rule would have held if the eligible set each month was the S&P 500 as of that month.

The rule is unchanged: `price[t-21] / price[t-252] - 1`, top 20% equal weight, month-end, one-session lag, long-only, gross at most 1, rest in SHY, 5 bp stock and 1 bp SHY. A name is eligible on a month-end only when it was an index member that day and it passes the same 252-day history screen. Prices from before it joined are allowed. Those prices were public. This run does not change the US champion.

## Membership and prices

Membership is the historical constituent file in `ai-experiments/data/backtest-pit/membership.csv`, from the public fja05680 record. It starts 1996-01-02. The last row is 2026-08-18, and that row is carried forward through the last price session, 2026-12-04. A row is the full index on that date. Dates between rows keep the previous row.

Prices are Yahoo adjusted closes from 2004-01-01. Of 993 symbols whose membership touches that window, 629 had a usable file. 364 did not. A file is usable only when its dates overlap that ticker's membership by at least 20 sessions, so a reused ticker that Yahoo now serves as a different company is dropped. Six same-company renames use the successor's Yahoo history: FB from META, ANTM from ELV, FBHS from FBIN, NLOK from GEN, VIAC from PARA, and WLTW from WTW. Mergers are not mapped onto the acquirer. Two series with a one-day adjusted move above 200% (CPWR, EP) have that day set to missing, and the 12-month signal is not allowed to cross the break.

Yahoo has deleted many dead tickers. Those names are missing from both the momentum book and the equal-weight book. The median month-end has a price for 74% of the index (369 of about 500). The share with a price rises over time, because the missing names are mostly older delistings:

| Year | Median share of members with a price |
| --- | --- |
| 2006 | 0.56 |
| 2008 | 0.61 |
| 2009 | 0.63 |
| 2015 | 0.74 |
| 2020 | 0.88 |
| 2022 | 0.92 |
| 2026 | 0.98 |

The locked test is the cleaner window. The train window is still a survivor-tilted subset of the index. Selection versus equal weight is only among the names that have a price. The comparison with SPY is not: SPY held the names this file cannot price.

## Results

Windows are the original dates. Train is 2006-2014, validation is 2015-2021, and the locked test is 2022-01-01 through 2026-12-04.

| Window | Book | CAGR | Sharpe | Max DD | Selection vs equal weight |
| --- | --- | --- | --- | --- | --- |
| Train | 12-1 | 0.081 | 0.454 | -0.542 | -0.041 / year, t = -1.32 |
| Train | Equal weight of priced members | 0.124 | 0.607 | -0.555 |  |
| Train | SPY | 0.079 |  | -0.552 | excess t = 0.19 |
| Validation | 12-1 | 0.134 | 0.726 | -0.349 | -0.007 / year, t = -0.31 |
| Validation | Equal weight of priced members | 0.143 | 0.785 | -0.399 |  |
| Validation | SPY | 0.148 |  | -0.337 | excess t = -0.41 |
| Test | 12-1 | 0.112 | 0.638 | -0.218 | +0.028 / year, t = 0.57 |
| Test | Equal weight of priced members | 0.088 | 0.596 | -0.211 |  |
| Test | SPY | 0.105 |  | -0.245 | excess t = 0.24 |

On the locked test the book compounded at 11.2% and SPY at 10.5%. Beta to SPY is 0.97 and the regression alpha is 1.4% a year. The monthly t-stat of the strategy minus SPY is 0.24. The premium over SHY has t = 1.27. None of those clear the pre-registered bar of 2. Train and validation both lost to equal weight of the same priced members, and validation also lost to SPY.

Test years for the 12-1 book: 2022 -8.2%, 2023 +13.5%, 2024 +22.7%, 2025 +10.1%, 2026 through December 4 +19.7%. The top five contributors (WDC, MRNA, MU, HWM, AVGO) are 17% of summed weight times return. Twenty random quintiles of the same eligible members, on the locked test, had a median selection of -0.5% a year. All 20 were below the real rule. The best random draw was +1.9%. Beating those 20 draws is not the confirmation bar. The selection t-stat on the same window is 0.57.

![Point-in-time S&P 500, locked test](../results/pit-test.png)

The original locked test, on today's 59 survivors, compounded at 0.221 against SPY at 0.109. That gap is not in this file. Here the same rule is close to buy-and-hold SPY, and the stock-picking gap versus equal weight is a positive point estimate on one window.

## Why the first backtest used a fixed list

The first book was 59 names with a complete Yahoo history, so the equal-weight comparison used the same names and the same prices. The write-up said that list is today's survivors. The later S&P check used today's constituents and still left out every company that had exited. A month-by-month member list also needs a price for names that later delisted. Yahoo does not keep most of those, which is why that file was not the first engine.

Membership on the rebalance date is the more realistic rule for who could have been bought. It is the universe used for the pattern comparison below. The published 59-name record stays the record of that fixed list. The missing delistings, about 44% of the index in 2006 and about 8% in 2022, are still absent from both the strategy and the equal-weight book.

## The two patterns that led on the original validation

On the original 59 names, two trials beat 12-1 on validation Sharpe and on active Sharpe, and neither was accepted. 6-1 momentum reached validation Sharpe 1.173 and active Sharpe 0.579, then missed the drawdown band. The average of the 6-1, 9-1, and 12-1 ranks reached validation Sharpe 1.060 and active Sharpe 0.393, then missed the same band. Those two, plus 12-1, were scored here before any of these point-in-time returns were used to pick among them. The confirmation bar is the same one used against cash and against equal weight: a monthly t-stat above 2. Here it is applied to the strategy minus SPY.

| Pattern | Train CAGR | Train t vs SPY | Validation CAGR | Validation t vs SPY | Test CAGR | Test t vs SPY | Test max DD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12-1 | 0.081 | 0.19 | 0.134 | -0.41 | 0.112 | 0.24 | -0.218 |
| 6-1 | 0.084 | 0.31 | 0.153 | 0.33 | 0.079 | -0.61 | -0.218 |
| 6/9/12 blend | 0.077 | -0.02 | 0.144 | 0.02 | 0.096 | -0.20 | -0.213 |
| SPY | 0.079 |  | 0.148 |  | 0.105 |  | -0.245 |

SPY's test CAGR is 0.105 in every row. No pattern clears a t-stat of 2 against SPY in any window. 6-1, the best of the original validation, compounded at 0.079 on this locked test against SPY at 0.105, with a validation drawdown of -0.415. The blend landed between 6-1 and 12-1, and still trailed SPY on the locked test. This read does not change the US champion.

![Point-in-time patterns, locked test](../results/pit-patterns-test.png)
