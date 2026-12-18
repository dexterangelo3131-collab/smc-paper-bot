// Cloudflare Worker: instant Telegram replies + reliable hourly runs for smc-paper-bot. Free plan is enough.
// Secrets (Worker > Settings > Variables, type "Secret"):
//   BOT_TOKEN      Telegram bot token (same as the GitHub secret)
//   CHAT_ID        your Telegram chat id (the only chat that gets answers)
//   GH_TOKEN       GitHub fine-grained token: only repo smc-paper-bot, permissions Actions: Read and write,
//                  Contents: Read and write (repository_dispatch needs Contents write)
//   WEBHOOK_SECRET any long random string; also used when registering the webhook
// Plain variable: REPO = "dexterangelo3131-collab/smc-paper-bot"
// Cron trigger: "7 * * * *"  (runs the hourly scan on time; GitHub's own schedule skips runs)

const gh = (env, path, body) =>
  fetch(`https://api.github.com/repos/${env.REPO}/${path}`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GH_TOKEN}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "smc-paper-bot-relay",
    },
    body: JSON.stringify(body),
  });

const tg = (env, text) =>
  fetch(`https://api.telegram.org/bot${env.BOT_TOKEN}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chat_id: env.CHAT_ID, text }),
  });

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    if (req.method !== "POST" || url.pathname !== "/telegram") return new Response("ok");
    if (req.headers.get("X-Telegram-Bot-Api-Secret-Token") !== env.WEBHOOK_SECRET)
      return new Response("forbidden", { status: 403 });
    const u = await req.json();
    const m = u.message;
    if (!m || !m.text || String(m.chat.id) !== String(env.CHAT_ID)) return new Response("ignored");
    const text = m.text.slice(0, 300);
    if (/^\/?(start|hi|hello)$/i.test(text.trim())) {
      await tg(env, "Send a trade idea, e.g.: BTC long 97200 stop 96400");
      return new Response("ok");
    }
    if (/^\/?scan$/i.test(text.trim())) {
      await gh(env, "actions/workflows/forward.yml/dispatches", { ref: "main" });
      await tg(env, "Running a full scan now (about 2 minutes).");
      return new Response("ok");
    }
    const r = await gh(env, "dispatches", { event_type: "ask", client_payload: { text } });
    await tg(env, r.ok ? "Checking it now, about 1 minute…" : `Relay error ${r.status}: check GH_TOKEN.`);
    return new Response("ok");
  },
  async scheduled(event, env, ctx) {
    ctx.waitUntil(gh(env, "actions/workflows/forward.yml/dispatches", { ref: "main" }));
  },
};
