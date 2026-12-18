"""Hourly forward test (paper only). Run: python -m smc_bot forward
Logs two strategies into the local paper ledger and prints a status line:
  m15   : 1H CRT + 15m FVG retrace, 4H bias + killzone, TP at 25% of the range, stop x1.5, 3h time stop
  trend : 20-day breakout, 4x ATR trailing stop, long only (BTC, ETH, SOL, BNB, XRP)
  ptrend: 20-day breakout, 3x ATR trailing stop, long only, same 5 coins: the A+ setup (forward_ptrend.py)
  ptrend4h: same breakout on 4h candles (120 bars), 3x ATR(4h) trail: candidate with more trades
  ptrend4h_ls: 4h 120-bar breakout long, plus shorts only while BTC daily close < 200d SMA, 3x ATR(4h) trail (candidate, trend_growth/REPORT_GROWTH.md)
  ltf_sweep: 4h trend-state bias + 15m liquidity sweep -> CHoCH entry, hold until the 4h trend ends (candidate, trend_growth/REPORT_GROWTH.md)
Writes data/health.json every run; data/ALERTS.txt after 3 failing runs in a row.
Telegram alerts (smc_bot/notify.py, 17 Dec): opens, closes, ALERT health, PC-off gaps, daily heartbeat.
ptrend4h_ls catches up on breakouts that closed while the PC was off (late entry, marked in the note).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import news as N
from . import paper as P
from . import strategies as ST
from . import strategy as S
from .data import fetch_bingx

M15_SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "LINK-USDT"]
TREND_SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]


def _daily(sym: str) -> pd.DataFrame:
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    return fetch_bingx(sym, "1d", start=start, cache=False).iloc[:-1]


def trend_trail(sym: str, strategy: str | None = None):
    if strategy == "ptrend":
        from .forward_ptrend import ptrend_trail
        return ptrend_trail(sym)
    if strategy == "ptrend4h":
        from .forward_ptrend import ptrend4h_trail
        return ptrend4h_trail(sym)
    if strategy == "ptrend4h_ls":
        from .forward_ptrend_ls import ptrend_ls_trail
        return ptrend_ls_trail(sym)
    if strategy == "ltf_sweep":
        from .forward_ltf import ltf_trail
        return ltf_trail(sym)
    _, st = ST.trend_breakout(_daily(sym), 20, 4.0, long_only=True, return_open=True)
    return st.get("trailing_stop") if st else None


def scan_m15(log: list):
    nt = pd.DatetimeIndex(N.load_history().time.unique())
    now = pd.Timestamp.now(tz="UTC")
    for sym in M15_SYMBOLS:
        try:
            px = fetch_bingx(sym, "15m", start=(now - pd.Timedelta(days=20)).strftime("%Y-%m-%d"), cache=False).iloc[:-1]
            cfg = S.Config(base_tf="15min", bias_tf="4h", setup_tf="1h", entry_model="fvg_retrace",
                           fvg_wait_bars=8, max_hold_setup_candles=3, news_times=nt)
            su = S.build_setups(px, cfg)
            su = su[su.bias_aligned & su.killzone & (su.entry_time >= now - pd.Timedelta("2h"))]
            for s in su.itertuples():
                d = int(s.direction)
                risk = abs(s.entry - s.stop) * 1.5
                pos = P.local_open(sym, d, float(s.entry), float(s.entry - d * risk),
                                   float(s.entry + (s.target - s.entry) * 0.25),
                                   opened=str(s.entry_time), key=f"m15|{sym}|{s.entry_time}|{d}",
                                   expires=str(s.entry_time + pd.Timedelta("3h")), strategy="m15",
                                   fee_entry=0.0002, note=f"score {int(s.score)}")
                if pos:
                    log.append(f"OPEN m15 {sym} {'LONG' if d == 1 else 'SHORT'} @ {s.entry:.5g}")
        except Exception as e:
            log.append(f"m15 {sym} error: {e}")


def scan_trend(log: list):
    for sym in TREND_SYMBOLS:
        try:
            d = _daily(sym)
            _, st = ST.trend_breakout(d, 20, 4.0, long_only=True, return_open=True)
            if st["status"].startswith("NEW ENTRY"):
                pos = P.local_open(sym, 1, st["close"], st["initial_stop"], None,
                                   opened=str(d.index[-1] + pd.Timedelta("1D")),
                                   key=f"trend|{sym}|{d.index[-1].date()}", strategy="trend",
                                   note="20d breakout, 4 ATR trail")
                if pos:
                    log.append(f"OPEN trend {sym} LONG @ {st['close']:.5g}, stop {st['initial_stop']:.5g}")
        except Exception as e:
            log.append(f"trend {sym} error: {e}")


HEALTH = P.STATE.parent / "health.json"


def _write_health(ok: bool, errors: list[str]):
    """data/health.json: last run, last clean run, consecutive failing runs. Read by monitor/dashboard."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    try:
        h = json.loads(HEALTH.read_text()) if HEALTH.exists() else {}
    except Exception:
        h = {}
    h["last_run_utc"] = now
    if ok:
        h["last_ok_utc"], h["consecutive_failures"] = now, 0
    else:
        h["consecutive_failures"] = int(h.get("consecutive_failures", 0)) + 1
    h["last_errors"] = errors[-5:]
    h["status"] = "OK" if ok else ("ALERT" if h["consecutive_failures"] >= 3 else "WARN")
    HEALTH.write_text(json.dumps(h, indent=2))
    if h["status"] == "ALERT":
        with open(P.STATE.parent / "ALERTS.txt", "a", encoding="utf-8") as f:
            f.write(f"{now} UTC: forward test failed {h['consecutive_failures']} runs in a row: {errors[-1:]}\n")


def _hours_since_last_run() -> float:
    try:
        h = json.loads(HEALTH.read_text())
        last = pd.Timestamp(h["last_run_utc"], tz="UTC")
        return (pd.Timestamp.now(tz="UTC") - last).total_seconds() / 3600
    except Exception:
        return 0.0


def run():
    import os
    gap_h = _hours_since_last_run()
    if os.getenv("GITHUB_EVENT_NAME") == "schedule" and gap_h < 0.67:
        print(f"last run {gap_h * 60:.0f} min ago (relay already ran it): skipped")
        return
    log = []
    n_closed_before = len(P._load()["closed"])
    try:
        P.local_update(trail_fn=trend_trail)
    except Exception as e:  # never let one bad request stop the whole hourly run
        log.append(f"update error: {e}")
    from .forward_ptrend import scan_ptrend, scan_ptrend4h
    from .forward_ptrend_ls import scan_ptrend_ls
    from .forward_ltf import scan_ltf
    for name, fn in (("m15", scan_m15), ("trend", scan_trend), ("ptrend", scan_ptrend), ("ptrend4h", scan_ptrend4h),
                     ("ptrend4h_ls", scan_ptrend_ls), ("ltf_sweep", scan_ltf)):
        try:  # one failing leg must not stop the others or the log line
            fn(log)
        except Exception as e:
            log.append(f"{name} error: {e}")
    s = P._load()
    cl = pd.DataFrame(s["closed"])
    summ = {"time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "balance": round(s["balance"], 2),
            "open": len(s["open"]), "closed": len(cl)}
    if len(cl):
        for strat, g in cl.groupby("strategy"):
            summ[strat] = f"n={len(g)} win {100 * g.win.mean():.0f}% avg {g.r.mean():+.2f}R"
    line = json.dumps(summ) + ("  | " + "; ".join(log) if log else "")
    print(line)
    with open(P.STATE.parent / "forward_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    errors = [m for m in log if "error" in m.lower()]
    _write_health(not errors, errors)
    try:  # Telegram alerts (smc_bot/notify.py); silently skipped when not set up
        from . import notify
        h = json.loads(HEALTH.read_text())
        notify.after_run(log, s["closed"][n_closed_before:], h, s, missed_hours=gap_h - 1 if gap_h > 1.5 else 0.0)
        if notify.DIAG:
            print(notify.DIAG)
        n_q = notify.poll_questions()
        if n_q:
            print(f"answered {n_q} question(s)")
    except Exception as e:
        print(f"notify error (ignored): {e}")
