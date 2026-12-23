"""Hourly forward test (paper only). Run: python -m smc_bot forward
Since 22 Dec 2026 it opens only the fixed 1:2 to 1:3 setups in rr_setups.py. The older legs (m15 with its 0.27:1 target,
and the trailing-stop legs, which have no fixed target) open nothing new; any trade they left open is still managed to
its own exit by local_update + trend_trail.
Writes data/health.json every run; data/ALERTS.txt after 3 failing runs in a row.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from . import paper as P
from . import strategies as ST
from .data import fetch_bingx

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
    from . import rr_setups
    found = []
    try:
        since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=max(gap_h, 1) + 0.25)  # GitHub skips runs: look back to the last one
        found = rr_setups.scan(log, since)
    except Exception as e:
        log.append(f"rr error: {e}")
    try:
        from . import gold_london
        gold_london.scan(log)  # paper only, never alerted
    except Exception as e:
        log.append(f"gold error: {e}")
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
        notify.after_run(log, s["closed"][n_closed_before:], h, s, missed_hours=gap_h - 1 if gap_h > 1.5 else 0.0,
                         found=found)
        if notify.DIAG:
            print(notify.DIAG)
        n_q = notify.poll_questions()
        if n_q:
            print(f"answered {n_q} question(s)")
    except Exception as e:
        print(f"notify error (ignored): {e}")
