# smc-paper-bot

Paper-only forward test of the trading bot, run hourly by GitHub Actions so it keeps going when the PC is off.
No exchange keys live here and nothing can place an order.

- Workflow: `.github/workflows/forward.yml` runs `python -m smc_bot forward` at :07 every hour and commits
  `data/paper_ledger.json`, `data/paper_journal.csv`, `data/health.json`, `data/forward_log.txt` back to the repo.
- Lead leg: `ptrend4h_ls` (4h 120-bar breakout, 3 ATR(4h) trail, shorts only while BTC < 200d SMA). Candidate,
  judge after ~60-80 trades. Other legs are research.
- Sniper (smc_bot/sniper.py): graded, sized entry cards when a leg opens + 4h "heads-up" within 1 ATR of a breakout level (once per level). Scanner CRT/SMC setups are not pushed (backtests: losing or unproven).
- Alerts: add the repo secret `TELEGRAM_BOT_TOKEN` (chat id is found from whoever pressed Start on the bot first; `TELEGRAM_CHAT_ID` optional) (Settings > Secrets and variables > Actions).
  Opens/closes, 3 failing runs in a row, gaps of 2h+, and a daily heartbeat after 9 AM Singapore.
- Run now: Actions tab > paper-forward > Run workflow.
