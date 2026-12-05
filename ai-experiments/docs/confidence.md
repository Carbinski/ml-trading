# How much confidence does the champion deserve?

Champion: `xsmom-12-1-top20`. Each month it holds the equal-weight top quintile of the 12-month return, skipping the most recent month, and parks the rest in SHY. Gross exposure is at most 1. The signal close earns the next session. Stock cost is 5 bp per dollar of notional.

"Could work" is three different claims. They do not have the same evidence.

The pre-registered bar, fixed before the locked test, is a monthly t-stat above 2. A positive point estimate with a smaller t-stat is not a confirmed edge. The locked test is 2022-01-01 through the 2026-12-01 session. The name list is today's survivors.

## Verdict

Low confidence that the ranking is a repeatable stock-picking edge. The book is a long equity sleeve with beta near 1, and beating cash on that sleeve is mostly the equity premium. The one statistic that clears the bar is the premium over SHY on the original 59 names in the locked test (t = 2.12). Selection versus equal weight of those same names does not clear it (t = 1.29), was negative in 2006-2014 (t = -0.85), and is weaker on current S&P names that were not in the original list.

This is not a sizing recommendation and it is not a forecast. Sixteen later variants failed the validation rule. That keeps the locked-test read from being the best of a searched set. It does not turn the unconfirmed selection gap into an edge.

## The three claims

| Claim | What the runs show | Confidence |
| --- | --- | --- |
| The book beats cash over a multi-year window | Locked-test premium t = 2.12. Beta to SPY on that window is 1.05. Train premium t was 1.62. Validation premium t was 3.36, in a bull market. | Modest, and it is mostly "this book was long stocks." |
| The ranking beats holding the same names in equal weight | Train selection -2.7%/year (t = -0.85). Validation +3.8%/year (t = 0.99). Locked test +9.0%/year (t = 1.29). Validation Sharpe for equal weight was higher (1.13 vs 1.04). | Low. The sign flipped across windows, and no window clears t = 2. |
| The same ranking works on other large caps | On 326 names with a price by 2005, locked-test selection is +4.1%/year (t = 0.88). After blanking prices from before index addition, +2.2%/year (t = 0.53). The full-history version that still includes the pre-index path is +7.1%/year (t = 1.39). On 222 current Nikkei names the locked-test selection t-stat is 0.01. | Low. The flattering US number shrinks when the pre-index run-up is removed, and the Tokyo book does not repeat the gap. |

Excess versus SPY on the original locked test has a monthly t-stat of 1.77 and an annualized alpha of about 0.10, with beta 1.05. Same standard, same conclusion: a positive point estimate on one window.

## Where the locked-test profit came from

AVGO, NVDA, AMD, LLY, and META are 62% of summed holding-weight times return on the original locked test. The book holds about twelve names. Five of them carry the result. On the 326 older disjoint names the top five are 20% of that sum, and they cluster in storage, semiconductors, and hardware. Less concentrated, and still one industry cycle.

Year path on the original locked test: 2022 was about flat (-0.8%) while SPY was -18.2%. Then 2023 +33.0%, 2024 +44.6%, 2025 +16.5% (behind equal weight's +20.3%), and 2026 through Dec 1 +19.7%. Growth of $1 ended near 2.66, versus 1.83 for equal weight and 1.66 for SPY. The drawdown on that window was -24%, in line with SPY. The train window drawdown was -48%. A paper-trading budget that uses only the test drawdown is using the lucky window.

## What is solid

Costs are not the story. Drag at 5 bp was 0.27 percentage points of locked-test CAGR. At 20 bp the test CAGR was still 0.211. Turnover was 5.46, about a full reshuffle of the book a few times a year, which a monthly rule can actually trade.

The test was not used to pick the rule. The champion is the pre-registered baseline. Rejected trials were not scored on the locked test. A shock to prices on and after 2018-01-01 left earlier target weights unchanged.

The disjoint check was a real attempt to see luck. The rank beat 20 random quintiles on the long-history names in 2022-2026 (real selection +4.1%/year, random median -0.4%, best random +2.8%). The monthly t-stat on that same gap is 0.88. Beating those 20 draws is not the confirmation bar, and both earlier windows on those names lost to equal weight.

## Tokyo

The same frozen rule on 222 current Nikkei names, in yen, does not raise the selection claim. Locked-test selection versus equal weight is +0.3% a year (t = 0.01). Equal weight had the higher CAGR (0.219 vs 0.199), the higher Sharpe (1.12 vs 0.80), and the shallower drawdown (-23% vs -39%). The premium versus a zero yen return clears t = 2, and equal weight clears it by more. Three adjusted series that more than tripled in one day were dropped before this read. The detail is in `ai-experiments/docs/tse.md`. The US champion is unchanged.

## What would raise confidence

A later sample, not this 2022-2026 window, on a list that includes names that left the index, with selection t above 2, and with the profit not sitting in a handful of winners. Train and validation would need the same sign as that new sample. None of that is in hand.

A point-in-time S&P 500 membership file, including names that later left, is scored in `ai-experiments/docs/pit.md`. On the names Yahoo still prices, locked-test selection versus equal weight is +2.8% a year (t = 0.57), and the book compounded at 0.112 versus 0.105 for SPY. That is the kind of list this section asked for, and the selection t-stat does not clear 2. The two patterns that beat 12-1 on the original validation, 6-1 momentum and the 6/9/12 blend, were scored on the same membership. Neither clears a monthly t-stat of 2 against SPY. 6-1 compounded at 0.079 on that locked test. Yahoo is missing many dead tickers, so the early years still cover only about 56% of the index in 2006 and about 92% in 2022. The US champion is unchanged.

Until then the frozen spec is a research book: same 59 names, same lag, no refit on 2022-2026, and a drawdown budget of at least the train window (-48%). It is not evidence for sizing a stock-picking edge.
