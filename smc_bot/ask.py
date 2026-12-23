"""Ask the bot (18 Dec 2026): the user sends a trade idea on Telegram, the bot answers with a checklist.

  "BTC long 97200 stop 96400"        "eth short 1480 sl 1500 tp 1420"        "EURUSD buy sl 1.0650"
  "gold long stop 3640 tp 3720"      (no entry = current price)

Answer: bias, every confirmation (D1/4H structure, mid-range, premium/discount, M15 sweep, M5 CHoCH with
displacement, killzone, red folder), stop size vs the user's cap, Exness costs in R (information only), R:R to the target (1:2 minimum) or the next 4H
liquidity, whether the A+ 4h trend agrees, a chart, and a verdict: SKIP / CAUTION / ALL CONFIRMATIONS.
The verdict is a checklist result, not a prediction. The user makes the call.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import broker as B

G10 = {"USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"}
ALIASES = {"GOLD": "NCCOGOLD2USD-USDT", "XAU": "NCCOGOLD2USD-USDT", "XAUUSD": "NCCOGOLD2USD-USDT",
           "SILVER": "NCCOXAG2USD-USDT", "XAG": "NCCOXAG2USD-USDT", "XAGUSD": "NCCOXAG2USD-USDT"}
_NUM = r"(\d+(?:\.\d+)?)"


def parse(text: str) -> dict | None:
    t = text.strip().upper().replace(",", "")
    side = 1 if re.search(r"\b(LONG|BUY)\b", t) else (-1 if re.search(r"\b(SHORT|SELL)\b", t) else None)
    if side is None:
        return None
    m = re.match(r"^/?([A-Z0-9]{2,15})(?:[-/]?USDT?)?\b", t)
    if not m:
        return None
    raw = m.group(1)
    if raw in ALIASES:
        sym, name, fx = ALIASES[raw], raw if raw not in ("XAU", "GOLD") else "XAUUSD", True
    elif len(raw) == 6 and raw[:3] in G10 and raw[3:] in G10:
        sym, name, fx = f"NCFX{raw[:3]}2{raw[3:]}-USDT", raw, True
    else:
        sym, name, fx = f"{raw}-USDT", raw, False
    stop = re.search(r"\b(?:STOP|SL)\s*@?\s*" + _NUM, t)
    tps = [float(x) for x in re.findall(r"\bTP\d?\s*@?\s*" + _NUM, t)]
    rest = re.sub(r"\b(?:STOP|SL|TP\d?)\s*@?\s*" + _NUM, " ", t)
    nums = re.findall(r"(?<![A-Z])" + _NUM, rest[m.end():])
    if not stop:
        return dict(error="Add a stop, for example: BTC long 97200 stop 96400")
    return dict(sym=sym, name=name, fx=fx, dir=side, entry=float(nums[0]) if nums else None,
                stop=float(stop.group(1)), tps=tps)


def _smc_now(sym: str, d: int) -> list[tuple[bool | None, str]]:
    """Your LTF confirmations right now: recent M15 sweep and M5 CHoCH with displacement in your direction."""
    from . import ltf_rules as R
    from .sniper_models import fetch_bingx
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    px5 = fetch_bingx(sym, "5m", start=start).iloc[:-1]
    pre = R.prepare(px5)
    n = len(px5)
    sw = [s for s in pre["sweeps"] if s[1] == d and s[0] >= n - 36]  # last 3h
    out = [(bool(sw), f"M15 sweep of {'sell' if d == 1 else 'buy'}-side liquidity in the last 3h"
            + (f" (extreme {sw[-1][2]:.5g})" if sw else ": none"))]
    ev = [e for e in pre["ev5"] if e[1] == d and e[0] >= n - 24]  # last 2h
    disp = [e for e in ev if e[3] >= 1.5]
    out.append((bool(disp), "M5 CHoCH/BOS with displacement in the last 2h" if disp else
                ("M5 structure break in the last 2h but WITHOUT displacement" if ev else "no M5 CHoCH in your direction yet")))
    return out


def _trend_state(sym: str) -> tuple[int, str]:
    """A+ 4h trend system on this coin: +1 long / -1 short / 0 flat (proven only on BTC/ETH/SOL/BNB/XRP)."""
    from .forward_ltf import _btc_bear_series, trend_state
    st = trend_state(sym, _btc_bear_series())
    v = int(st.iloc[-1]) if len(st) else 0
    return v, {1: "LONG", -1: "SHORT", 0: "flat"}[v]


def analyze(q: dict) -> str:
    from . import sniper_models as SM
    from .chart import with_chart
    sym, name, d = q["sym"], q["name"], q["dir"]
    side = "LONG" if d == 1 else "SHORT"
    now = pd.Timestamp.now(tz="UTC")
    SM._CTX.clear()
    SM.load_news(now)
    c = SM.context(sym, "-2h" if q["fx"] else None)
    entry = q["entry"] or c["price"]
    stop = q["stop"]
    risk = (entry - stop) * d
    if risk <= 0:
        return f"{name} {side}: your stop {stop:.5g} is on the wrong side of the entry {entry:.5g}."
    pct = risk / entry * 100
    listed = sym in B.MARKETS
    fee_r = 2 * B.side_cost(sym, market=True) * entry / risk  # spread + slippage, in and out
    checks = [(c["d1"] == d, f"D1 structure {'agrees' if c['d1'] == d else 'does NOT agree'} ({SM._trend_word(c['d1'])})"),
              (c["h4"] == d, f"4H structure {'agrees' if c['h4'] == d else 'does NOT agree'} ({SM._trend_word(c['h4'])})"),
              SM._range_check(c["pd"], d), SM._side_check(c["pd"], d)]
    try:
        checks += _smc_now(sym, d)
    except Exception as e:
        checks.append((None, f"LTF check unavailable ({type(e).__name__})"))
    kz = now.hour in SM.KILLZONES_UTC
    checks.append((kz, "inside London/NY killzone now" if kz else "outside the killzones now"))
    nn = SM._news_near(now)
    checks.append((not nn, "no USD red folder within 2h" if not nn else "RED FOLDER within 2h: " + "; ".join(nn)))
    cap = 0.3 if q["fx"] else 0.6
    checks.append((pct <= cap, f"stop {pct:.2f}% {'within' if pct <= cap else 'WIDER than'} your cap ({cap}%"
                   + (", ~30 pips" if q["fx"] else "") + ")"))
    if listed:
        checks.append((None, f"{B.NAME} spread and slippage ~{fee_r:.2f}R (for information)"))
    elif not q["fx"]:
        checks.append((None, f"{name} is NOT on {B.NAME}'s crypto list (only BTC and ETH against USD)"))
    tgt = q["tps"][0] if q["tps"] else (c["hi"] if d == 1 else c["lo"])
    rr = (tgt - entry) * d / risk if np.isfinite(tgt) else np.nan
    if np.isfinite(rr) and rr > 0:
        checks.append((rr >= 1.995, f"R:R {'meets' if rr >= 1.995 else 'BELOW'} your 1:2 minimum: 1:{rr:.1f} to {'your TP' if q['tps'] else 'next 4H liquidity'} {tgt:.5g}"))
    else:
        checks.append((None, "no 4H liquidity ahead: target is your call"))
    trend_line = ""
    if not q["fx"]:
        try:
            v, w = _trend_state(sym)
            proven = sym in {"BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"}
            checks.append((v == d if v else None, f"A+ 4h trend system is {w}" + ("" if proven else " (not proven on this coin)")))
            trend_line = ("Only the 4h trend direction has shown a real edge in testing. "
                          + ("You're WITH it." if v == d else "You're AGAINST it." if v == -d else "It's flat now."))
        except Exception:
            pass
    bad = [t for x, t in checks if x is False]
    hard = [t for t in bad if "WIDER" in t or "RED FOLDER" in t or "MID-RANGE" in t or "BELOW your" in t]
    ok = sum(1 for x, _ in checks if x)
    tot = sum(1 for x, _ in checks if x is not None)
    if hard:
        verdict = "SKIP: " + "; ".join(hard)
    elif bad:
        verdict = f"CAUTION: {len(bad)} confirmation(s) missing. Your call."
    else:
        verdict = "ALL CONFIRMATIONS. Your call: no confirmation stack has a proven edge by itself."
    lines = [f"{name} {side} @ {entry:.5g}, stop {stop:.5g} ({pct:.2f}%). Price now {c['price']:.5g}.",
             f"VERDICT: {verdict}",
             f"Confirmations {ok}/{tot}:",
             *[("  ✅ " if x else ("  ❌ " if x is False else "  • ")) + t for x, t in checks],
             B.size_line(sym, entry, stop)]
    if trend_line:
        lines.append(trend_line)
    return with_chart("\n".join(lines), sym=sym, tf="15m", entry=entry, stop=stop,
                      targets=q["tps"] or ([tgt] if np.isfinite(rr) and rr > 0 else []),
                      title=f"{name} {side} - your idea ({ok}/{tot} confirmations)")


HELP = ("Send me a trade idea and I'll check it:\n"
        "  BTC long 97200 stop 96400\n  eth short 1480 sl 1500 tp 1420\n  EURUSD buy sl 1.0650\n  gold long stop 3640 tp 3720\n"
        "No entry = current price. I check bias, sweep, CHoCH, range, killzone, news, costs in R and R:R. You decide.")


def answer(text: str) -> str:
    q = parse(text or "")
    if q is None:
        return HELP
    if "error" in q:
        return q["error"]
    try:
        return analyze(q)
    except Exception as e:
        return f"Couldn't check {q.get('name')}: {type(e).__name__}. Prices come from BingX, is it listed there? ({str(e)[:100]})"
