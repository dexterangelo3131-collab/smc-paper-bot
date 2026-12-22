"""Telegram alerts for the paper forward test (added 17 Dec 2026). Paper only: this module sends text, nothing else.

Setup (once):
  1. In Telegram, message @BotFather, send /newbot, pick a name. It gives you a bot token.
  2. Put it in trading-bot/.env as  TELEGRAM_BOT_TOKEN=...   (never paste it in chat or commit it)
  3. Open your new bot in Telegram and press Start (or send it "hi").
  (GitHub runner: add only the repo secret TELEGRAM_BOT_TOKEN; the chat id is found automatically.)
  4. Run:  .venv\\Scripts\\python -m smc_bot telegram
     It finds your chat id, saves TELEGRAM_CHAT_ID to .env and sends a test message.

What it sends: the tested 1:2 to 1:3 setups (rr_setups.py, at most 2 a run),
health ALERT (3 failing runs in a row) and recovery, scanner gaps, and a morning check. Paper trades are NOT pinged:
the paper ledger keeps running silently as the honest track record. If Telegram is not set up or is
unreachable, the forward test carries on exactly as before.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / ".env"
STATE = ROOT / "data" / "notify_state.json"
API = "https://api.telegram.org"
DIAG = ""  # last chat-id lookup result, printed by the forward run (never contains the token)


def _env() -> dict:
    out = {}
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):  # real env vars win (cloud runner secrets)
        if os.getenv(k):
            out[k] = os.environ[k]
    return out


def _auto_chat_id(tok: str) -> str | None:
    """No TELEGRAM_CHAT_ID given (cloud runner): use the chat that pressed Start on the bot, found once via
    getUpdates and remembered in data/notify_state.json (chat ids are not secret; the token is)."""
    st = _load_state()
    if st.get("chat_id"):
        return str(st["chat_id"])
    global DIAG
    try:
        r = requests.get(f"{API}/bot{tok}/getUpdates", timeout=15).json()
        chats = [u.get("message", {}).get("chat", {}) for u in r.get("result", [])]
        chats = [c for c in chats if c.get("id") and c.get("type") == "private"]
    except Exception as ex:
        DIAG = f"telegram unreachable: {type(ex).__name__}"
        return None
    if not r.get("ok"):
        DIAG = f"telegram refused the token: {r.get('description')}"
        return None
    if not chats:
        DIAG = "telegram token OK but no chat yet: open the bot in Telegram and press Start"
        return None
    DIAG = "telegram chat found"
    st["chat_id"] = chats[0]["id"]  # the FIRST person who messaged the bot, then locked
    STATE.write_text(json.dumps(st, indent=2))
    try:  # first contact: confirm right away instead of waiting for the 9 AM heartbeat
        requests.post(f"{API}/bot{tok}/sendMessage", timeout=15, data={"chat_id": st["chat_id"],
                      "text": "Paper bot alerts are ON (GitHub, hourly). Paper trading only. You'll get trade "
                              "opens/closes, health alerts and a heartbeat after 9 AM each day."})
    except Exception:
        pass
    return str(st["chat_id"])


def _creds() -> tuple[str | None, str | None]:
    e = _env()
    tok = e.get("TELEGRAM_BOT_TOKEN")
    chat = e.get("TELEGRAM_CHAT_ID") or (_auto_chat_id(tok) if tok else None)
    return tok, chat


def enabled() -> bool:
    tok, chat = _creds()
    return bool(tok and chat)


def send(text: str) -> bool:
    """Send one message (with its chart image first, if it carries one). Never raises."""
    tok, chat = _creds()
    if not tok or not chat:
        return False
    spec = getattr(text, "chart", None)
    if spec:
        try:
            from .chart import render
            png = render(spec)
            requests.post(f"{API}/bot{tok}/sendPhoto", data={"chat_id": chat, "caption": spec.get("title", "")[:1000]},
                          files={"photo": ("chart.png", png, "image/png")}, timeout=30)
        except Exception as e:
            print(f"chart skipped: {type(e).__name__}: {e}")
    try:
        r = requests.post(f"{API}/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000], "disable_web_page_preview": "true"},
                          timeout=15)
        return r.ok
    except Exception:
        return False


def _set_env_var(key: str, value: str):
    lines = ENV.read_text(encoding="utf-8").splitlines() if ENV.exists() else []
    lines = [ln for ln in lines if not ln.split("=", 1)[0].strip() == key]
    lines.append(f"{key}={value}")
    ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def setup() -> str:
    """Find the chat id of whoever pressed Start on the bot, save it to .env, send a test message."""
    tok = _env().get("TELEGRAM_BOT_TOKEN")
    if not tok:
        return "No TELEGRAM_BOT_TOKEN in trading-bot/.env yet. Create the bot with @BotFather and add the token there."
    try:
        r = requests.get(f"{API}/bot{tok}/getUpdates", timeout=15).json()
    except Exception as ex:
        return f"Could not reach Telegram: {ex}"
    if not r.get("ok"):
        return f"Telegram refused the token: {r.get('description')}. Check TELEGRAM_BOT_TOKEN in .env."
    chats = [u.get("message", {}).get("chat", {}) for u in r.get("result", [])]
    chats = [c for c in chats if c.get("id")]
    if not chats:
        return "No messages yet. Open your bot in Telegram, press Start (or send 'hi'), then run this again."
    chat = chats[-1]
    _set_env_var("TELEGRAM_CHAT_ID", str(chat["id"]))
    ok = send("SMC bot alerts are on. Paper trading only. You'll get trade opens/closes, health alerts "
              "and a daily heartbeat here.")
    who = chat.get("username") or chat.get("first_name") or chat["id"]
    return f"Saved chat id for {who}. Test message {'sent' if ok else 'FAILED to send'}."


# ------------------------------------------------------------------ forward-test hooks
def _load_state() -> dict:
    try:
        return json.loads(STATE.read_text()) if STATE.exists() else {}
    except Exception:
        return {}


def _fmt_close(c: dict) -> str:
    side = "LONG" if c.get("direction") == 1 else "SHORT"
    return (f"CLOSE {c.get('strategy')} {c.get('symbol')} {side} ({c.get('exit_kind')}) "
            f"@ {float(c.get('exit', 0)):.5g}: {float(c.get('r', 0)):+.2f}R, ${float(c.get('pnl', 0)):+.2f}")


def after_run(log: list[str], new_closed: list[dict], health: dict, ledger: dict, now: datetime | None = None,
              missed_hours: float = 0.0, found: list | None = None) -> list[str]:
    """Build and send this run's alerts. Returns the messages (for tests and the log)."""
    now = now or datetime.now(timezone.utc)
    st = _load_state()
    msgs = []
    # only the tested 1:2 to 1:3 setups; the paper ledger runs silently as the track record (no open/close pings)
    try:
        from . import rr_setups
        msgs += rr_setups.alerts(found or [], st.setdefault("rr_sent", {}), pd.Timestamp(now))
    except Exception as e:
        print(f"rr alerts failed: {type(e).__name__}: {e}")
    if missed_hours >= 12:  # GitHub skips a few hours most days, and the next run looks back over the gap
        msgs.append(f"Scanner was not running for about {missed_hours:.0f} h. Setups in that window may be missed.")
    # one failing run (a BingX hiccup) is normal; alert only at ALERT = 3 failing runs in a row
    status = health.get("status", "OK")
    level, prev = ("ALERT" if status == "ALERT" else "OK"), st.get("last_status", "OK")
    if level != prev:
        if level == "OK":
            msgs.append("Bot recovered: the last run had no repeated failures.")
        else:
            errs = "; ".join(health.get("last_errors", [])[-2:])[:600]
            msgs.append(f"Bot health {status}: {health.get('consecutive_failures')} failing run(s) in a row. {errs}")
    sgt = now.astimezone(timezone.utc).timestamp() + 8 * 3600
    sgt_day = datetime.fromtimestamp(sgt, timezone.utc).strftime("%Y-%m-%d")
    sgt_hour = datetime.fromtimestamp(sgt, timezone.utc).hour
    if sgt_hour >= 9 and st.get("last_heartbeat_sgt_day") != sgt_day:
        cl = ledger.get("closed", [])
        msgs.append(f"Morning check: scanner running, health {status}. No message = no 1:2 to 1:3 setup right now. "
                    f"Silent paper track record: {len(cl)} closed, balance ${ledger['balance']:.2f}. "
                    "No message like this by 10 AM = scanner not running.")
        st["last_heartbeat_sgt_day"] = sgt_day
    for m in msgs:
        send(m)
    st["chat_id"] = _load_state().get("chat_id", st.get("chat_id"))
    st["last_status"] = level
    if enabled():  # only consume the heartbeat once Telegram is actually set up
        STATE.write_text(json.dumps(st, indent=2))
    return msgs


def wide_scan() -> list[str]:
    """Every-4h wide scan (all liquid coins + G10 FX + metals) -> one Telegram digest. Never raises."""
    from . import wide_scan as W
    st = _load_state()
    now = pd.Timestamp.now(tz="UTC")
    last = pd.Timestamp(st["last_wide"]) if st.get("last_wide") else None
    if last is not None and now.floor("4h") <= last:
        print(f"wide scan: no new 4h close since {last}: skipped")
        return []
    look = "4h15min" if last is None else str(min(max(now - last + pd.Timedelta("15min"), pd.Timedelta("4h15min")),
                                                  pd.Timedelta("24h")))
    try:
        msgs = W.run(st.setdefault("wide", {}), lookback=look)
    except Exception as e:
        print(f"wide scan failed: {e}")
        return []
    for m in msgs:
        send(m)
    if enabled():
        cur = _load_state()  # keep chat id and other keys written meanwhile
        cur["wide"] = st["wide"]
        cur["last_wide"] = now.isoformat()
        STATE.write_text(json.dumps(cur, indent=2))
    return msgs


def reply(text: str):
    """Answer one trade question from the user (ask.py), chart first."""
    from .ask import answer
    send(answer(text))


def poll_questions() -> int:
    """Fallback when no instant relay is set up: answer messages sent to the bot since the last run.
    Only the locked chat is answered. Returns how many were answered. Never raises."""
    tok, chat = _creds()
    if not tok or not chat:
        return 0
    st = _load_state()
    try:
        r = requests.get(f"{API}/bot{tok}/getUpdates", params={"offset": st.get("update_offset", 0), "timeout": 0},
                         timeout=20).json()
    except Exception:
        return 0
    if not r.get("ok"):  # e.g. 409 when the Cloudflare webhook relay is active: it handles questions instead
        return 0
    n, off = 0, st.get("update_offset", 0)
    for u in r.get("result", []):
        off = max(off, u["update_id"] + 1)
        msg = u.get("message") or {}
        if str(msg.get("chat", {}).get("id")) != str(chat) or not msg.get("text"):
            continue
        if msg["text"].strip().lower() in ("/start", "start", "hi", "hello"):
            continue
        reply(msg["text"])
        n += 1
    cur = _load_state()
    cur["update_offset"] = off
    STATE.write_text(json.dumps(cur, indent=2))
    return n
