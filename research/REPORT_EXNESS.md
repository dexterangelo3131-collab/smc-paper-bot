# Exness instead of BingX (23 Dec 2026)

BTC and ETH, 1-minute exits, Jan 2020 to 21 Dec 2026, 1:3 target. R is before costs. Full table: results/exness.csv.

| Setup | Trades | Win | R per trade | 2020-23 | 2024-26 | BingX cost | Exness cost |
|---|---|---|---|---|---|---|---|
| Daily 20-day breakout | 81 | 44% | +0.62 | +0.84 | +0.25 | 0.01 | 0.01 |
| 4h 120-bar breakout | 180 | 40% | +0.57 | +0.69 | +0.38 | 0.03 | 0.02 |
| Daily CRT with 4h trend | 118 | 36% | +0.39 | +0.45 | +0.30 | 0.07 | 0.05 |
| 4H CRT + 1h CHoCH with 4h trend | 91 | 40% | +0.37 | +0.82 | **-0.20** | 0.09 | 0.06 |
| 4h Supertrend + 200 EMA | 246 | 32% | +0.27 | +0.27 | +0.27 | 0.05 | 0.04 |
| 15m zone with 4h trend | 596 | 31% | +0.25 | +0.24 | +0.28 | 0.21 | 0.17 |
| 4H CRT + 1h FVG with 4h trend | 222 | 33% | +0.20 | +0.12 | +0.31 | 0.09 | 0.07 |

- Exness's help centre lists only BTC and ETH against the dollar. SOL, BNB and XRP alerts are off.
- 4H CRT + 1h CHoCH lost on these two coins in 2024-26, so it is tracked on paper only. The sample is small (91 trades).
- The range for 4H CRT + 1h FVG includes zero on these two coins (-0.03 to +0.44). It was kept because both periods are positive.
- These are the same trades that picked the setups, cut to two coins. This is not fresh evidence.

## Assumptions
- Exness spread: 0.04% (BTC) and 0.06% (ETH) round trip, no commission, plus 0.02% slippage a side on market orders and stops.
  From a third party's March 2026 averages on a Standard account ($18 and $1.20), rounded up. Weekends and news are wider.
- Swap is not in the cost. Exness advertises crypto as swap-free. If an account is charged, the daily breakout costs about
  0.09R more and the 4h breakout 0.05R (column swap_if_charged).
- Prices are Binance spot, not Exness quotes. No Exness price history was available.

## Order size
Exness's smallest orders are 0.01 lot BTCUSD (0.01 BTC) and 0.1 lot ETHUSD (0.1 ETH). At $46,845 BTC, a typical 5% breakout stop
loses about $23 on the smallest order, not $5. Standard Cent accounts trade BTCUSDc with a 0.01 BTC contract, 100 times
smaller. The ETHUSDc contract size is not stated, so the bot gives no cent size for ETH.

## Why prices still come from BingX
Exness has no public price API. The MetaTrader5 Python package ships only for Windows and needs an open terminal, so it can't run
on the hourly GitHub job.
