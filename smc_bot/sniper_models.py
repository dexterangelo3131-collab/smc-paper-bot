"""Every strategy the user taught, scanned hourly and pushed to Telegram with its HONEST backtest verdict.

Added 17 Dec 2026 at the user's request ("make sure it applies every strategy i taught you").
Most of these LOST after BingX fees in the backtests. They are alerted anyway, so the user can watch
them play out, but each alert says plainly what the evidence is. Paper only: nothing here trades.

  pdf     : the user's own rule sheet: 4H structure bias, no mid-range, M15 liquidity sweep, M5 CHoCH with
            displacement, entry on the retest, stop beyond the sweep, max stop 0.6%, killzones only,
            TP1 1R (half + breakeven), TP2 2R                                  (smc_bot/ltf_rules.py)
  crt     : Candle Range Theory: D1 / H4 CRT sweep of the prior candle, 4 entry versions (smc_bot/strategy.py)
  ict2022 : ICT 2022 model: NY 8:30-11:00 sweep of resting liquidity, MSS, FVG retrace (smc_bot/ict_models.py)
  mech    : PB Blake's Mech model: NY 9:30-11:00 key level, iFVG close-through, market entry (ict_models.py)
The trend breakouts and the 4h-bias + 15m sweep->CHoCH model are paper legs; their opens are alerted by
sniper.entry_cards.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .data import fetch_bingx as _fetch


def fetch_bingx(sym, interval, start, cache=True):
    """Cached (data/raw, kept between GitHub runs by actions/cache): only new candles are downloaded."""
    df = _fetch(sym, interval, start=start, cache=True)
    return df[df.index >= pd.Timestamp(start, tz="UTC")]

SYMBOLS = {  # symbol -> (name, daily offset for CRT days: forex/gold use 17:00 New York days)
    "BTC-USDT": ("BTC", None), "ETH-USDT": ("ETH", None), "SOL-USDT": ("SOL", None),
    "LINK-USDT": ("LINK", None), "HYPE-USDT": ("HYPE", None),
    "NCFXEUR2USD-USDT": ("EURUSD", "-2h"), "NCCOGOLD2USD-USDT": ("XAUUSD", "-2h"),
}
VERDICT = {  # kind -> (tier, verdict label, evidence in one line)
    "trend4h": ("A+", "BEST EVIDENCE", "4h close beyond the 120-bar (20-day) range. Strict walk-forward 2020-26: +0.42R/trade "
                                         "after fees (95% CI +0.24 to +0.63). Confirmation check 2019-26: with D1 structure "
                                         "agreeing +0.83R (n=337), against it +0.24R (n=62, unproven); killzone and news made "
                                         "no difference. Most trades lose small; a few long trends pay."),
    "aplus": ("A+", "BEST EVIDENCE", "Daily 20-day breakout. Walk-forward 2021-26 +0.72R (CI +0.20 to +1.40); lumpy, the top 5 "
                                       "trades made 77% of the profit."),
    "trend4h_short": ("WATCH", "UNPROVEN HEDGE", "Bear-market breakdown short (BTC below its 200-day average). Shorts alone: CI spans "
                                                  "zero. A crash hedge, not an edge."),
    "ltf": ("WATCH", "UNPROVEN", "Your 4h-trend + 15m sweep->CHoCH model. Backtest +0.85R but only when HELD until the 4h trend "
                                 "ends; 19% win, 30-loss streaks; fixed 2R/3R targets made it ~0 after fees."),
    "crt_wk": ("WATCH", "UNPROVEN", "Daily CRT that swept last WEEK's high/low: +0.25R on BTC/ETH, but in-sample and data-mined."),
    "pdf": ("INFO", "LOSING", "Your rule sheet (4H bias, M15 sweep, M5 CHoCH + displacement, retest). Backtest: -0.15R per "
                              "trade after fees in the sealed 2026 test."),
    "crt": ("INFO", "NO EDGE", "CRT: 0 of 42 market x version cells had an after-fee edge; about a coin flip before fees."),
    "ict2022": ("INFO", "LOSING", "ICT 2022 model: about -0.1R per trade BEFORE fees on BTC/ETH 2020-26; no edge on NQ either."),
    "mech": ("INFO", "LOSING AFTER FEES", "PB Blake Mech: small edge before fees (+0.09 to +0.14R) but -0.33R after BingX fees. "
                                          "1R win rate 51%, not the 70-80% claimed."),
    "m15": ("INFO", "LOSING", "1H CRT + 15m FVG: -0.13R per trade after fees on 1-minute data."),
    "trend_old": ("INFO", "FLAT", "20d breakout with a 4 ATR trail: flat in 2026. Kept for comparison."),
}
FX = {"EURUSD", "XAUUSD"}
KILLZONES_UTC = (7, 8, 9, 12, 13, 14)  # London 3-6 PM, NY 8-11 PM Philippines/Singapore time
TIER_ICON = {"A+": "A+ SETUP", "WATCH": "WATCH", "INFO": "FYI (losing model)"}


def _fmt(px: float) -> str:
    return f"{px:.5g}"


def _trend_word(t: int) -> str:
    return {1: "bullish", -1: "bearish"}.get(int(t), "ranging")


_CTX: dict = {}
_NEWS: list = []


def context(sym: str, off: str | None) -> dict:
    """Bias + dealing range from 60 days of cached 1h candles (once per symbol per run)."""
    if sym in _CTX:
        return _CTX[sym]
    from . import smc
    from .data import resample
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    px = fetch_bingx(sym, "1h", start=start)
    last_close = px.index[-1] + pd.Timedelta("1h")
    d = resample(px, "1D", offset=off)
    d = d[d.index + pd.Timedelta("1D") <= last_close]
    h4 = resample(px, "4h")
    h4 = h4[h4.index + pd.Timedelta("4h") <= last_close]
    ds, hs = smc.structure(d, 2), smc.structure(h4, 2)
    price = float(px.close.iat[-1])
    lo, hi = float(hs.last_low[-1]), float(hs.last_high[-1])
    pdz = smc.premium_discount(price, lo, hi)
    _CTX[sym] = dict(d1=int(ds.trend[-1]), h4=int(hs.trend[-1]), lo=lo, hi=hi, pd=pdz, price=price)
    return _CTX[sym]


def load_news(now: pd.Timestamp):
    """USD red folders this week (ForexFactory export). Best effort."""
    global _NEWS
    try:
        from . import news as N
        w = N.red_folders_this_week(("USD",))
        _NEWS = [(t, e) for t, e in zip(w.time, w.event)]
    except Exception:
        _NEWS = []


def _news_near(when: pd.Timestamp, hours: float = 2.0) -> list[str]:
    out = []
    for t, e in _NEWS:
        if abs((t - when).total_seconds()) <= hours * 3600:
            out.append(f"{e} {t.tz_convert('Asia/Singapore').strftime('%a %H:%M')} SGT")
    return out


def _range_check(pdz: float, d: int) -> tuple[bool | None, str]:
    """Your rule: no trade mid-range. Also says whether the side matches premium/discount."""
    if not np.isfinite(pdz):
        return None, "4H dealing range unknown"
    if pdz > 1:
        where = "ABOVE the 4H range (breakout)"
    elif pdz < 0:
        where = "BELOW the 4H range (breakdown)"
    else:
        where = f"{pdz * 100:.0f}% of the 4H range ({'discount' if pdz < 0.5 else 'premium'})"
    mid = 0.4 <= pdz <= 0.6
    return (not mid), ("MID-RANGE: your no-trade zone, " if mid else "not mid-range: ") + where


def _side_check(pdz: float, d: int) -> tuple[bool | None, str]:
    if not np.isfinite(pdz) or pdz < 0 or pdz > 1:
        return None, "premium/discount: price outside the 4H range"
    good = (d == 1 and pdz < 0.5) or (d == -1 and pdz > 0.5)
    want = "discount" if d == 1 else "premium"
    return good, f"{'long' if d == 1 else 'short'} from {want}" if good else f"{'long' if d == 1 else 'short'} NOT from {want}"


def brief(kind: str, sym: str, name: str, off: str | None, side: str, entry: float, stop: float,
          when: pd.Timestamp, model: str, checks: list[tuple[bool | None, str]], plan: list[str] | None = None,
          all_conf_note: str = "", chart: dict | None = None) -> str:
    """An analyst's brief: bias, confirmations (model-specific + common), levels, news, evidence.
    The user makes the call and sets their own risk and target."""
    tier, label, why = VERDICT[kind]
    d = 1 if side == "LONG" else -1
    lines = []
    try:
        c = context(sym, off)
        lines.append(f"Bias: D1 {_trend_word(c['d1'])}, 4H {_trend_word(c['h4'])}. Price {_fmt(c['price'])}.")
        checks = list(checks) + [
            (c["d1"] == d, f"D1 structure {'agrees' if c['d1'] == d else 'does NOT agree'}"),
            (c["h4"] == d, f"4H structure {'agrees' if c['h4'] == d else 'does NOT agree'}"),
            _range_check(c["pd"], d),
            _side_check(c["pd"], d),
        ]
        tgt = c["hi"] if d == 1 else c["lo"]
        liq = (f"Next 4H liquidity: {_fmt(tgt)} ({(tgt - entry) / abs(entry - stop) * d:+.1f}R). Your target, your call."
               if np.isfinite(tgt) and (tgt - entry) * d > 0 else "No 4H swing level ahead: trail it or pick your own target.")
    except Exception:
        liq = ""
    kz = when.hour in KILLZONES_UTC
    checks.append((kz, "inside London/NY killzone" if kz else "outside the killzones"))
    nn = _news_near(when)
    checks.append((not nn, "no USD red folder within 2h" if not nn else "RED FOLDER within 2h: " + "; ".join(nn)))
    ok = sum(1 for x, _ in checks if x)
    tot = sum(1 for x, _ in checks if x is not None)
    risk = abs(entry - stop)
    pct = risk / entry * 100 if entry else 0
    fee_r = (0.0007 * 2 * entry) / risk if risk > 0 else 0
    sgt = when.tz_convert("Asia/Singapore").strftime("%a %H:%M")
    missing = [t for x, t in checks if x is False]
    top = ("✅ ALL CONFIRMATIONS\n" if not missing else "")
    out = [f"{top}{TIER_ICON[tier]} [{label}] {name} {side} ({model})",
           f"Signal {sgt} SGT. Entry ref {_fmt(entry)}, invalidation {_fmt(stop)} ({pct:.2f}% away"
           + (f", fees ~{fee_r:.2f}R" if fee_r >= 0.05 else "") + ").",
           *lines,
           f"Confirmations {ok}/{tot}:",
           *[("  ✅ " if x else ("  ❌ " if x is False else "  • ")) + t for x, t in checks]]
    if plan:
        out.append("PLAN (yours to adjust):")
        out += ["  " + x for x in plan]
        out.append(f"  Size for $5 risk: {5 / risk:.4g} units (${5 / risk * entry:,.0f} notional)." if risk > 0 else "")
    if liq:
        out.append(liq)
    out.append(f"Evidence: {why}")
    if not missing and all_conf_note:
        out.append(all_conf_note)
    text = "\n".join(x for x in out if x)
    if chart is not None:
        from .chart import with_chart
        return with_chart(text, sym=sym, entry=entry, stop=stop,
                          title=f"{name} {side} - {model} ({ok}/{tot} confirmations)", **chart)
    return text


PDF_ALL_NOTE = ("Honest note: stacking EVERY confirmation did NOT help in testing. BTC/ETH/SOL 2022-26 after fees: "
                "rule sheet -0.23R/trade (n=432); with D1 agree + right side of range + no red folder -0.37R "
                "(n=86, 41% win). More confirmations gave fewer and worse trades.")


def scan_pdf(sym: str, name: str, cutoff: pd.Timestamp) -> list[tuple[str, str]]:
    """Your rule sheet. Alerts when the setup is ARMED (CHoCH done, limit waiting at the retest), with a full
    plan, and again if it fills before an alert could go out."""
    from . import ltf_rules as R
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    px5 = fetch_bingx(sym, "5m", start=start).iloc[:-1]
    p = R.LtfParams(max_stop_pct=0.3 if name in FX else 0.6)  # FX: the 30-pip cap is ~0.3%
    pending: list = []
    tr = R.run(px5, R.prepare(px5), p, pending)
    off = SYMBOLS[sym][1]
    base = [(True, "M15 liquidity sweep (wick through a swing, close back in)"),
            (True, "M5 CHoCH with displacement")]
    out = []
    for q in pending:
        d = q["direction"]
        side = "LONG" if d == 1 else "SHORT"
        exp = q["expires"].tz_convert("Asia/Singapore").strftime("%H:%M")
        plan = [f"Entry: LIMIT {_fmt(q['entry'])} (retest of the broken M5 level). Cancel if not filled by {exp} SGT "
                f"or if TP1 trades first.",
                f"Stop: {_fmt(q['stop'])} (beyond the sweep, {q['risk_pct']:.2f}%).",
                f"TP1: {_fmt(q['tp1'])} (1R): close half, stop to breakeven.",
                f"TP2: {_fmt(q['tp2'])} (2R).",
                "Time stop: 4h after the fill."]
        out.append((f"pdf|{sym}|{q['sweep_time']}", brief(
            "pdf", sym, name, off, side, q["entry"], q["stop"], q["armed_time"], "your rule sheet, ARMED",
            base + [(True, f"stop within your cap ({q['risk_pct']:.2f}%)")], plan, PDF_ALL_NOTE,
            chart=dict(tf="5m", targets=[q["tp1"], q["tp2"]],
                       marks=[(q["sweep_time"], q["sweep_ext"], "M15 sweep")]))))
    if len(tr):
        for t in tr[tr.entry_time >= cutoff].itertuples():
            side = "LONG" if t.direction == 1 else "SHORT"
            risk = abs(t.entry - t.stop)
            plan = [f"Already FILLED at {_fmt(t.entry)}: only take it if price is still near the entry.",
                    f"Stop {_fmt(t.stop)}, TP1 {_fmt(t.entry + risk * t.direction)} (half + breakeven), "
                    f"TP2 {_fmt(t.entry + 2 * risk * t.direction)}."]
            # same key as the armed alert: no second message if the armed one already went out
            out.append((f"pdf|{sym}|{t.sweep_time}", brief(
                "pdf", sym, name, off, side, t.entry, t.stop, t.entry_time, "your rule sheet, retest filled",
                base + [(True, "retest filled"), (True, f"stop within your cap ({t.risk_pct:.2f}%)")], plan, PDF_ALL_NOTE,
                chart=dict(tf="5m", targets=[t.entry + risk * t.direction, t.entry + 2 * risk * t.direction],
                           marks=[(t.sweep_time, t.stop, "M15 sweep")]))))
    return out


def scan_crt(sym: str, name: str, off: str | None, cutoff: pd.Timestamp, news_times) -> list[tuple[str, str]]:
    from . import strategy as S
    from .backtest import VARIANTS
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60)).strftime("%Y-%m-%d")
    px = fetch_bingx(sym, "1h", start=start).iloc[:-1]
    out, seen = [], set()
    for v in ("D1 CRT, 1h FVG retrace limit entry", "D1 CRT, enter at close",
              "H4 CRT, 1h FVG retrace limit entry", "H4 CRT, enter at close"):
        su = S.build_setups(px, S.Config(daily_offset=off, news_times=news_times, **VARIANTS[v]))
        if su.empty:
            continue
        for s in su[su.entry_time >= cutoff].itertuples():
            tf = v[:2]
            k = (tf, int(s.direction))
            if k in seen:
                continue  # entry versions share one CRT signal
            seen.add(k)
            kind = "crt_wk" if tf == "D1" and bool(getattr(s, "swept_key_level", False)) else "crt"
            side = "LONG" if s.direction == 1 else "SHORT"
            model = f"{v}; CRT target {_fmt(s.target)}"
            chk = [(True, f"{tf} candle swept the prior candle's {'low' if s.direction == 1 else 'high'} and closed back in"),
                   (bool(getattr(s, "swept_key_level", False)), "swept last week's high/low"),
                   (True if "FVG" in v else None, "1h FVG retrace entry" if "FVG" in v else "entry at the close (no LTF confirmation)")]
            out.append((f"crt|{sym}|{tf}|{s.entry_time}|{s.direction}",
                        brief(kind, sym, name, off, side, float(s.entry), float(s.stop), s.entry_time, model, chk,
                              chart=dict(tf="1h", targets=[float(s.target)]))))
    return out


def scan_ict(sym: str, name: str, cutoff: pd.Timestamp, now: pd.Timestamp) -> list[tuple[str, str]]:
    """ICT 2022 + Mech on today's New York session. Only runs 8:00-13:00 New York (needs 1m data)."""
    from . import ict_models as M
    ny = now.tz_convert(M.NY)
    if not (8 <= ny.hour < 13) or ny.weekday() >= 5 and name in FX:
        return []
    start = (now - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    df = fetch_bingx(sym, "1m", start=start).iloc[:-1][["open", "high", "low", "close"]]
    m1 = M.to_arr(df)
    tfs = {k: M.to_arr(M.resample(df, k)) for k in (1, 2, 3, 4, 5, 15, 60)}
    day = pd.Timestamp(ny.date())
    out = []
    for kind, s in (("ict2022", M.find_2022_v2(m1, tfs, day)), ("mech", M.find_mech_v2(m1, tfs, day))):
        if not s:
            continue
        t = pd.Timestamp(int(s["t_entry"]), tz="UTC")
        if t < cutoff:
            continue
        side = "LONG" if s["side"] == 1 else "SHORT"
        stop = float(s["stop_sweep"])
        entry = float(s["entry"])
        tgt = entry + (entry - stop) * 2  # 2R, as tested
        if kind == "ict2022":
            model = f"ICT 2022, {s['tf']}m FVG limit filled, tested with a 2R target {_fmt(tgt)}"
            chk = [(True, "NY session liquidity swept"), (True, "market structure shift"), (True, "FVG in the displacement leg")]
        else:
            model = f"PB Blake Mech, {s['tf']}m iFVG trigger, tested with a 2R target {_fmt(tgt)}"
            chk = [(True, "key level hit (session high/low or HTF FVG)"), (True, "iFVG closed through by a body")]
        out.append((f"{kind}|{sym}|{t}", brief(kind, sym, name, SYMBOLS[sym][1], side, entry, stop, t, model, chk,
                                               chart=dict(tf="5m", targets=[tgt], marks=[(t, entry, "trigger")]))))
    return out


def run(seen: dict, now: pd.Timestamp | None = None, lookback: str = "75min") -> list[str]:
    """New setups from every taught model since the last run, one message. Never raises."""
    now = now or pd.Timestamp(datetime.now(timezone.utc))
    cutoff = now - pd.Timedelta(lookback)
    last = seen.get("_last_run")
    if last:  # GitHub sometimes skips scheduled runs: look back to the previous run (dedupe stops repeats), max 24h
        cutoff = max(min(cutoff, pd.Timestamp(last) - pd.Timedelta("15min")), now - pd.Timedelta("24h"))
    seen["_last_run"] = now.isoformat()
    _CTX.clear()
    load_news(now)
    try:
        from . import news as N
        nt = pd.DatetimeIndex(N.load_history().time.unique())
    except Exception:
        nt = None
    found, errs = [], []
    for sym, (name, off) in SYMBOLS.items():
        for fn in (lambda: scan_pdf(sym, name, cutoff), lambda: scan_crt(sym, name, off, cutoff, nt),
                   lambda: scan_ict(sym, name, cutoff, now)):
            try:
                found += fn()
            except Exception as e:
                errs.append(f"{name}: {type(e).__name__}: {e}"[:160])
    new = [(k, m) for k, m in found if k not in seen]
    for k, _ in new:
        seen[k] = now.isoformat()
    for k in [k for k, v in seen.items() if pd.Timestamp(v) < now - pd.Timedelta(days=4)]:
        seen.pop(k)  # keep the state file small
    if errs:
        print("sniper_models errors: " + "; ".join(errs[:5]))
    if not new:
        return []
    digest = lambda m: m.startswith("FYI") and "PLAN (" not in m  # entry plans always get their own message
    main = [m for _, m in new if not digest(m)]
    main.sort(key=lambda m: 0 if "A+ SETUP" in m.split("\n", 2)[0 if not m.startswith("✅") else 1] else 1)
    fyi = [m for _, m in new if digest(m)]
    if fyi:  # losing models: one compact digest, not a ping each
        rows = []
        for m in fyi:
            ln = m.split("\n")
            head = ln[0].replace("FYI (losing model) ", "")
            conf = next((x for x in ln if x.startswith("Confirmations")), "").rstrip(":")
            rows.append(f"• {head}\n  {ln[1]} {conf}.")
        main.append("FYI, models that LOST in backtests (shown so you can watch them, not to trade):\n"
                    + "\n".join(rows))
    return main
