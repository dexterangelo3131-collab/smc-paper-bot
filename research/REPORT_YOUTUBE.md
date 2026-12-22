# Do YouTube and GitHub strategies work at 1:2 to 1:3? (22 Dec 2026)

**Two do well enough to alert on, and a third is worth tracking on paper.** I read the transcripts of 14 videos and the strategies in Freqtrade's public GitHub collection, rewrote the testable rules
(no code was copied or run) and tested 22 strategies (24 counting variants) on up to four timeframes, with and without the bot's 4h trend filter.

| Setup | Trades at 1:3 | Win at 1:2 / 1:3 | R at 1:2 / 1:3, before fees | Fee | 7 unseen coins at 1:3 | Longest losing run at 1:3 |
|---|---|---|---|---|---|---|
| 15m supply/demand zone, with the 4h trend ([TradingLab](https://www.youtube.com/watch?v=e-QmGJU1XYc)) | 1,341 | 40% / 31% | +0.20 / +0.26 | 0.15R | +0.19 (+0.08 to +0.29) | 15 |
| 4h Supertrend(8,4) flip + 200 EMA ([Quant Tactics](https://www.youtube.com/watch?v=53yqW60SDPk)) | 607 | 39% / 31% | +0.18 / +0.23 | 0.04R | +0.44 (+0.26 to +0.63) | 14 |

BTC, ETH, SOL, BNB, XRP, Jan 2020 to 21 Dec 2026. At zero edge a 1:2 trade wins 33% and a 1:3 trade wins 25%.
Unseen coins: LINK, DOGE, ADA, LTC, AVAX, DOT, NEAR. They were downloaded after both setups and all settings were fixed.

**Paper only:** the 3h volatility breakout (idea from Freqtrade's VolatilitySystem example): 1,340 trades, 31% win and +0.22R at 1:3,
fee 0.03R, and +0.17R (+0.06 to +0.30) on the unseen coins. It is not sent to Telegram because it was flat in 2026 (-0.02R) and had a run of 21 losses.

Every setup that reached the bar, or nearly did, was run on the unseen coins (`finalists.py`):

| Setup, 1:3 before fees | First 5 coins | Unseen coins | Unseen, 2024-26 |
|---|---|---|---|
| 4h Supertrend + 200 EMA | +0.23 | +0.44 (+0.25 to +0.63) | +0.44 |
| 15m zone + 4h trend | +0.26 | +0.19 (+0.08 to +0.29) | +0.21 |
| 1h zone + 4h trend | +0.29 | +0.18 (0.00 to +0.37) | +0.40 |
| 3h volatility breakout | +0.22 | +0.17 (+0.06 to +0.30) | +0.18 |
| 1h Bollinger pullback | +0.22 | +0.17 (+0.02 to +0.33) | -0.01 |
| 4h DEMA 200 + Supertrend | +0.20 | +0.16 (-0.02 to +0.34) | +0.22 |
| Asia sweep, tight range + 4h trend | +0.41 (170 trades) | +0.16 (-0.10 to +0.43) | -0.19 |

## Why these two
- Both were profitable at 1:3 in every year from 2020 to 2026, on all 5 coins, and in both 2020-23 and 2024-26.
- Both beat random entries (same coin, side, stop size and target): zone +0.19R better (+0.09 to +0.29, random entries drawn from the
  same 4h trend), Supertrend +0.21R better (+0.02 to +0.40).
- Almost every nearby setting is also profitable, so neither depends on one lucky number (`robust.py`).
- A zone alert that arrives 1 to 4 hours late still works, as long as price has not touched the entry (+0.26 to +0.31R).

## What to distrust
- **The zone setup is thin after fees.** Its stop is about 0.5% wide, so fees take 0.15R and leave about +0.11R. If fills are slightly
  worse (price must go 0.03% past the limit), it falls to +0.18R before fees and about zero after them. The Supertrend setup keeps most of its profit.
- **The Supertrend result on the first five coins could be partly luck.** Its range nearly touches zero and it was one of many tries.
  The unseen coins are the stronger evidence, but they cover the same years and move with the first five.
- Prices are Binance spot, not BingX perps. Funding is not included. Supertrend trades last about 40 hours, zone trades under an hour.
- EUR/USD and gold (zone): fees take about 0.5R, all of the profit.

## What failed (R at 1:3, before fees)
| Strategy | Result |
|---|---|
| Asia range sweep + CHoCH, "1:3 mechanical" (Diamant Trades) | As shown: +0.04. With a tight-range rule I had to define myself: +0.19, and the 0.27R fee takes all of it |
| First 4h candle re-entry scalp, 2M views (Data Trader) | +0.04, fee 0.20R |
| New York opening range breakout, retest versions | +0.10 to +0.11, fee 0.23 to 0.40R |
| Opening range + displacement (Trade with Pat, "79% win rate") | +0.18 on 414 trades, 29% win rate at 1:3, range includes zero |
| Break and retest | -0.02 to 0.00 |
| 9/20 EMA cross at a level | +0.02 on 15m, +0.08 on 1h |
| EMA 200 + RSI + engulfing, supply/demand (Pat), Bollinger squeeze | Some positive results on 1h to 8h, but below +0.20R or not clearly better than random entries |
| Other Freqtrade ideas: triple Supertrend, MACD, EMA 20/50, hlhb, OBV | The good ones only work with the 4h trend, where random entries do about as well |

Full table: `youtube/results.csv` (`trend` = 1 means only trades with the 4h trend, `ctl` = random entries, `edge` = R minus random).

## Method
1-minute candles decide every exit. Stop first when stop and target share a minute. Limit orders need a trade through the level, and the
fill minute can stop the trade but never pay the target. One open trade per coin and setup. Ranges resample whole weeks across all coins.
The bar was the same as in REPORT_RR.md, plus beating random entries. "With the 4h trend" is the bot's own trend state.
Where a video left a rule open I had to choose, so a failure means my reading of it failed. The live detectors (`smc_bot/yt_setups.py`) gave the same
zones as the research code on BTC and XRP, and 79 of 80 Supertrend signals matched, as did 40 of 40 volatility signals on ETH. Replaying the two alert setups on 60 days of BingX candles would have sent 39 alerts, about 4 or 5 a week.

Run: `export YT_LAB=folder`, `python dl.py BTCUSDT` for each coin, then `study.py`, `robust.py`, `fresh.py`, `finalists.py` (needs numba).
