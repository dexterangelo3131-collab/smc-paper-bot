# Instant replies + on-time hourly scans (free, ~10 minutes, once)

Why: GitHub's own hourly schedule skipped most runs on 17-18 Dec, and the bot can only read your Telegram
questions when it runs. This small Cloudflare Worker fixes both: it starts the scan every hour on time and
forwards each question to GitHub, so you get an answer in about a minute.

1. GitHub token: github.com > Settings > Developer settings > Fine-grained tokens > Generate.
   Repository access: only `smc-paper-bot`. Permissions: Actions = Read and write, Contents = Read and write.
2. Cloudflare: sign up free at dash.cloudflare.com > Workers & Pages > Create > Worker > "Hello World".
   Deploy, then Edit code: paste all of `relay/worker.js`, Deploy.
3. Worker > Settings > Variables and Secrets: add Secrets BOT_TOKEN, CHAT_ID, GH_TOKEN, WEBHOOK_SECRET
   (any long random text) and a Text variable REPO = dexterangelo3131-collab/smc-paper-bot.
4. Worker > Settings > Triggers > Cron Triggers: add `7 * * * *`.
5. Register the webhook: open this in your browser (fill in your values):
   https://api.telegram.org/bot<BOT_TOKEN>/setWebhook?url=https://<your-worker>.workers.dev/telegram&secret_token=<WEBHOOK_SECRET>
   It should say "Webhook was set".
6. Send your bot: `BTC long 97200 stop 96400`. You get "Checking it now", then the chart and checklist.

Your chat id: send /start, then on the hourly run the repo's data/notify_state.json has "chat_id".
Undo: open .../setWebhook?url= (empty) and the hourly run answers questions again (slower).
