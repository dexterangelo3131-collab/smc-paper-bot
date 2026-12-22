# Which setups work at 1:2 to 1:3? (22 Dec 2026)

**Five do, and all five trade with a 4h or daily trend.** Together, at 1:3, they won 37% of 1,593 trades and made +0.40R per
trade before fees (95% range +0.25 to +0.55). Fees cost about 0.05R. In 2024-26 they made +0.26R (+0.05 to +0.46).

| Setup (BTC, ETH, SOL, BNB, XRP) | Trades at 1:3 | Win at 1:2 | R at 1:2 | Win at 1:3 | R at 1:3 | 2024-26 at 1:3 | Fee | Longest losing run at 1:3 |
|---|---|---|---|---|---|---|---|---|
| Daily 20-day breakout, long | 207 | 51% | +0.50 | 45% | +0.73 | +0.29 | 0.01R | 18 |
| 4h 120-bar breakout, long | 434 | 47% | +0.39 | 39% | +0.51 | +0.25 | 0.02R | 16 |
| Daily CRT, entry at the close, with the 4h trend | 282 | 38% | +0.10 | 34% | +0.33 | +0.27 | 0.07R | 14 |
| 4H CRT + 1h CHoCH, with the 4h trend | 184 | 40% | +0.16 | 38% | +0.31 | +0.24 | 0.07R | 8 |
| 4H CRT + 1h FVG retrace, with the 4h trend | 486 | 39% | +0.14 | 33% | +0.23 | +0.25 | 0.07R | 15 |

All R figures are before fees, as the user asked. At zero edge a 1:2 trade wins 33% and a 1:3 trade wins 25%.

## What to distrust
- **The trend does most of the work in the CRT setups.** Random entries inside the same 4h trend, with the same stop and target,
  made +0.10 to +0.14R at 1:3. CRT added +0.13 to +0.21R on top, but each of those ranges includes zero.
  The breakouts clearly beat random long entries (by +0.38R and +0.44R; ranges exclude zero).
- **Results are fading.** All five together at 1:3, by year from 2020: +0.81, +0.78, **-0.23 (2022)**, +0.57, +0.33, +0.28, +0.16 (2026).
- **No single setup clears zero by itself in 2024-26.** Only the five together do.
- **It was picked from 43 setup versions at 3 targets,** and the selection rule was written after seeing the table. The 2024-26
  data had been looked at in earlier studies too. Expect live results below these.
- Prices are Binance spot, not BingX perps. Funding is not included, and it costs long breakouts held for days the most.

## What was dropped (R before fees, at 1:2 / 1:3)
| Setup | Result |
|---|---|
| Your rule sheet (4H bias, M15 sweep, M5 CHoCH retest) | -0.02 / +0.01, a coin flip. Fees take another 0.21R |
| The m15 leg (1H CRT + 15m FVG) | +0.01 / 0.00. Its old target was 0.27:1 |
| 4H CRT without the trend filter, all entries | -0.01 to +0.02 / 0.00 to +0.06 |
| Daily CRT without the trend filter | 0.00 to +0.02 / 0.00 to +0.07 |
| Daily CRT that swept last week's level | +0.03 to +0.08 / -0.08 to +0.12, range includes zero |
| 15m sweep -> CHoCH with the 4h trend | +0.08 / +0.16, no better than random entries in the same trend (+0.06 / +0.09) |
| 4H CRT at the close with the 4h trend | +0.09 / +0.14, and the 0.15R fee takes all of it |
| Breakdown shorts in a bear market | 4h: +0.12 / +0.12, range includes zero. Loses in 2021, 2023, 2024 and 2025 |

## Rule for making the list
At 1:3: at least +0.20R per trade before fees, 95% range above zero, positive in both 2019-23 and 2024-26, and positive on 4 of 5 coins.
Breakouts also passed with 1.5 and 2 ATR stops. The 3 ATR stop was kept because it scored best and was already in use.

## Method
1-minute candles, Oct 2019 to 21 Dec 2026 (SOL from Aug 2020). Stop first when stop and target share a minute. Limit orders need a trade through
the level, and the fill minute can stop the trade but never pay the target. One open trade per coin and setup. Ranges resample whole
weeks across all coins. `rr_study.py` makes `results/rr_summary.csv`; `rr_checks.py` makes `results/rr_checks.csv`.
Replaying the live code over four 10-day windows matched the research stop on 50 of 52 trades and would have sent 34 alerts.
