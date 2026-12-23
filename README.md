# smc-paper-bot

Hourly trading ANALYST on GitHub Actions: looks for tested 1:2 to 1:3 setups and sends Telegram briefs
(bias, confirmations, invalidation, news, honest backtest verdict). The user decides and trades by hand.
No exchange keys live here and nothing can place an order. A paper ledger runs silently as the track record.

- Workflow: `.github/workflows/forward.yml` runs `python -m smc_bot forward` at :07 every hour and commits
  `data/paper_ledger.json`, `data/paper_journal.csv`, `data/health.json`, `data/forward_log.txt` back to the repo.
- Setups (smc_bot/rr_setups.py and yt_setups.py, since 22 Dec 2026): six setups with a fixed 1:2 to 1:3 target on BTC and ETH, plus two tracked on paper only. Evidence: research/REPORT_RR.md and research/REPORT_YOUTUBE.md.
  Each new one opens a 1:3 paper trade. Telegram gets at most two a run, one per coin and direction in 24 hours.
- Broker: Exness on MetaTrader 5 (smc_bot/broker.py: symbols, lot sizes, costs; evidence in research/REPORT_EXNESS.md). Setups are found on BingX public
  prices, because Exness has no public price API and the MT5 Python package needs Windows with an open terminal.
- Not run hourly any more: the m15 and trailing-stop legs, the model digest (sniper_models.py, its context helpers are still used),
  4h heads-ups (sniper.py) and the wide scan (`python -m smc_bot widescan` still works by hand).
- Alerts: add the repo secret `TELEGRAM_BOT_TOKEN` (chat id is found from whoever pressed Start on the bot first; `TELEGRAM_CHAT_ID` optional) (Settings > Secrets and variables > Actions).
  Also sent: 3 failing runs in a row, gaps of 12h+, and a daily heartbeat after 9 AM Singapore.
- Run now: Actions tab > paper-forward > Run workflow.
