# Forex study, 23 Dec 2026

**Result: none of the forex strategies tested makes money reliably on the major pairs after spread. One gold setup came close, so it goes on the paper ledger only.**

## Method
- Hourly Dukascopy bid candles, May 2003 to 30 Nov 2026: EURUSD, GBPUSD, USDJPY, AUDUSD, NZDUSD, USDCAD, USDCHF, gold (silver was run, not analysed).
- Rules were judged on 2004-14 and 2015-20. To go on, a rule had to be profitable in both, with a pooled 95% range above zero and 300+ trades. The survivors were written down (forex/PROTOCOL.md) and only then run, once, on 2021 to Nov 2026.
- About 310 variants: 22 entry ideas x trend filter (all, with, against) x target (1:2, 1:3), plus time-of-day windows, the Tokyo-fix effect, currency strength and mean reversion in crosses.
- Entry at the next hour's open. If a candle touches stop and target, the stop counts. 95% ranges resample whole weeks, because pairs move together.
- Assumed cost per round trip, slippage included: EURUSD 1.0 pip, GBPUSD 1.3, USDJPY 1.2, AUDUSD 1.2, USDCHF 1.5, NZDUSD and USDCAD 1.6, gold 0.01% of price (about $0.36). These are assumptions, not measured Exness spreads. No overnight swaps.

## Major pairs
No fixed 1:2 or 1:3 rule qualified (0 of 130). 2004-14: 31 of 130 were above zero, none with its 95% range above zero. In 2021-26 only 17 of 130 were above zero.

| Idea (all pairs, 1:3) | Net R 2004-14 | 2015-20 | 2021-26 |
|---|---|---|---|
| 4h close back across the 20 EMA | +0.02 | +0.09 | **-0.08** |
| Daily Bollinger reversal | +0.08 | +0.04 | +0.08, range -0.08 to +0.24 (never qualified) |
| USDJPY into the Tokyo fix on 5/10 days (stop 0.25 ATR) | +0.11 | +0.11 | **-0.02** (qualified, then died) |

London breakouts, Asian-range sweeps, previous-day and previous-week sweeps, daily and 4h CRT, 20/55-day breakouts, inside days, RSI(2), weekend gaps, London-fix trades, currency strength: none qualified.

**Ignoring costs does not rescue it.** Judged before costs, six rules pass 2004-20 (Asian-range sweep, 4h 20 EMA cross, previous-day sweep variants, +0.04 to +0.08R). In 2021-26 they made -0.05 to +0.05R before costs and every 95% range included zero. This check was run after the unseen years were opened.

## Gold
Five gold rules went to the unseen years. None had a 95% range above zero there.

| Gold rule, 1:3 | Net R 2004-20 | Net R 2021-26 | 95% range 2021-26 |
|---|---|---|---|
| London breakout of the Asian range | +0.09 | +0.07 | -0.01 to +0.16 |
| Same, only with the 50-day trend | +0.14 | +0.05 | -0.05 to +0.17 |
| 4h close back across the 20 EMA | +0.13 | +0.12 | -0.06 to +0.30 (longs only; shorts -0.01) |
| Inside day / NR7 breakout | +0.14 | +0.10 | -0.09 to +0.31 (longs only; shorts -0.04) |
| Previous-day breakout | +0.08 | -0.01 | -0.12 to +0.12 |

The first one is kept for paper: longs and shorts earned the same (+0.07R each) in 2021-26, and random entries with the same hour, direction, stop size and trend made +0.01R. It was a secondary candidate in the protocol; the primary (with the trend) did no better than random entries.

What it looks like, 2021-26: 141 trades a year, 44% won, about 10R a year (roughly 5% a year at 0.5% risk), worst drawdown 17.5R, 11 losses in a row, 56% of months green. 2024 lost. **Only 7% of trades reach the 1:3 target; 52% are closed by the 24h limit.** At double the assumed cost it keeps +0.05R.

A 48h limit or a 1:2 target scored higher in 2021-26, but that was looked at after the unseen years were opened, so it is not evidence.

Size: the median stop is about 0.59% of price, about $21 at $3,600. Exness's smallest gold order on a normal account is 0.01 lot (1 oz), so that is about $21 at risk, not $5.

## Files
`forex/main.py` then `rep.py`, `batch2.py`, `gotobi.py`, `control.py 2004 2021` (dev), then `holdout.py`, `control.py 2021 2027`, `desc.py`. Set DUKA_DIR to the candle folder. `parity.py`: the live detector gave the same 452 signals as the research code for 2024-26.
