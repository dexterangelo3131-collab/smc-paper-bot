"""Command line.

  python -m smc_bot bias   BTC-USDT
  python -m smc_bot check  BTC-USDT [--variant "D1 CRT, wait 1h CHoCH"]
  python -m smc_bot scan                      # every instrument, every variant, fresh setups only
  python -m smc_bot flow   BTC-USDT           # live buys/sells snapshot
  python -m smc_bot news                      # this week's USD red folders + historical reaction stats
  python -m smc_bot prenews [HOURS]           # forex pre-release briefing: consensus, related data, price context, verdict
  python -m smc_bot backtest crypto|fx
  python -m smc_bot paper  scan|update|status [--demo]   # local ledger (default) or BingX VST demo
  python -m smc_bot forward                   # HOURLY paper forward test (m15 + trend) -> data/paper_journal.csv
  python -m smc_bot widescan                  # every liquid coin + G10 FX + metals, HTF models -> Telegram digest
  python -m smc_bot telegram                  # one-time Telegram alert setup (token in .env), sends a test message
  python -m smc_bot monitor                   # build data/monitor.html and open it in the browser
  python -m smc_bot trend                     # trend-following status (20d breakout, 4 ATR trail)
  python -m smc_bot carry                     # live funding: what delta-neutral carry would earn
  python -m smc_bot m15    BTC-USDT           # high-win-rate 15m CRT candidate (unproven)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    from . import analysis as A, news as N, orderflow as OF, paper as P
    from .backtest import VARIANTS

    ap = argparse.ArgumentParser(prog="smc_bot")
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--variant", default="D1 CRT, 1h FVG retrace limit entry", choices=list(VARIANTS))
    ap.add_argument("--demo", action="store_true", help="use the BingX VST demo account (needs .env)")
    ap.add_argument("--risk-usdt", type=float, default=50.0)
    ap.add_argument("--forward-test", action="store_true",
                    help="paper-log every fresh D1 CRT setup, not only TAKE verdicts, to measure it live")
    a = ap.parse_args(argv)

    if a.cmd == "bias":
        print(json.dumps(A.daily_bias(a.arg or "BTC-USDT"), indent=2, default=str))
    elif a.cmd == "check":
        print(A.render(A.check(a.arg or "BTC-USDT", a.variant)))
    elif a.cmd == "scan":
        for sym in A.INSTRUMENTS:
            for v in VARIANTS:
                try:
                    r = A.check(sym, v, with_flow=False)
                except Exception as e:
                    print(f"{sym} {v}: error {e}")
                    continue
                s = r.get("setup")
                if s and s["fresh"]:
                    print(A.render(A.check(sym, v)))
                    print()
        print("scan done (only FRESH setups are printed)")
    elif a.cmd == "flow":
        snap = OF.snapshot(a.arg or "BTC-USDT")
        print(json.dumps(snap, indent=2, default=float))
    elif a.cmd == "news":
        w = N.red_folders_this_week()
        print("USD red folders this week (UTC):")
        print(w[["time", "event", "forecast", "previous"]].to_string(index=False))
        p = ROOT / "data" / "results" / "news_stats.csv"
        if p.exists():
            st = pd.read_csv(p)
            fams = {f for f in N.FAMILIES if w.event.str.contains(N.FAMILIES[f], regex=True).any()}
            print("\nHistorical reaction for those event families:")
            print(st[st.family.isin(fams)].round(2).to_string(index=False))
    elif a.cmd == "prenews":
        from .prenews import briefing
        txt = briefing(hours_ahead=float(a.arg or 48))
        print(txt)
        out = ROOT / "data" / "prenews_briefing.txt"
        out.write_text(txt, encoding="utf-8")
        print(f"\n(saved to {out})")
    elif a.cmd == "forward":
        from .forward import run
        run()
    elif a.cmd == "ask":
        import os
        from .notify import reply
        reply(a.arg or os.getenv("ASK_TEXT", ""))
    elif a.cmd == "widescan":
        from .notify import wide_scan
        for m in wide_scan():
            print(m)
    elif a.cmd == "telegram":
        from .notify import setup
        print(setup())
    elif a.cmd == "monitor":
        import webbrowser
        from .monitor import build
        out = build()
        print(f"monitor page written to {out}")
        webbrowser.open(out.as_uri())
    elif a.cmd == "trend":
        # The one strategy family that held up: 20-day breakout, 4x ATR trailing stop, long only.
        from . import strategies as ST
        from .data import fetch_bingx
        for sym in ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]:
            start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
            d = fetch_bingx(sym, "1d", start=start).iloc[:-1]
            _, st = ST.trend_breakout(d, 20, 4.0, long_only=True, return_open=True)
            print(sym, json.dumps(st, default=float))
    elif a.cmd == "carry":
        for sym in ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]:
            f = OF.funding_oi(sym).get("funding_rate_%")
            if f is not None:
                print(f"{sym}: funding {f:+.4f}% per period -> ~{f * 3 * 365:+.1f}% a year if it stayed here "
                      f"({'short perp + long spot earns it' if f > 0 else 'carry is negative: stay out'})")
    elif a.cmd == "m15":
        # Highest-win-rate LTF candidate: 1H CRT + 15m FVG retrace, 4H bias + killzone, TP 25%, stop x1.5.
        # Unproven: ~80-86% win but about 0R after fees. Use for paper trading only.
        from . import strategy as S
        from .data import fetch_bingx
        sym = a.arg or "BTC-USDT"
        start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
        px = fetch_bingx(sym, "15m", start=start).iloc[:-1]
        cfg = S.Config(base_tf="15min", bias_tf="4h", setup_tf="1h", entry_model="fvg_retrace",
                       fvg_wait_bars=8, max_hold_setup_candles=3,
                       news_times=pd.DatetimeIndex(N.load_history().time.unique()))
        su = S.build_setups(px, cfg)
        su = su[su.bias_aligned & su.killzone]
        if su.empty:
            print("no qualifying setup in the last 30 days")
        else:
            s = su.iloc[-1]
            d = int(s.direction)
            risk = abs(s.entry - s.stop) * 1.5
            stop = s.entry - d * risk
            tp = s.entry + (s.target - s.entry) * 0.25
            age = (px.index[-1] - s.entry_time).total_seconds() / 3600
            print(f"{sym} last setup {s.entry_time} ({age:.1f}h ago): {'LONG' if d == 1 else 'SHORT'} "
                  f"limit {s.entry:.5g}, stop {stop:.5g} ({risk / s.entry * 100:.2f}%), TP {tp:.5g}")
            print("history: ~82% win rate but ~0R after fees (2024-25 -0.01R, 2026 holdout +0.06R): NOT a proven edge")
    elif a.cmd == "backtest":
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_backtests.py"), a.arg or "crypto"], cwd=ROOT)
    elif a.cmd == "paper":
        sub = a.arg or "status"
        if sub == "status":
            s = P._load()
            print(json.dumps({k: s[k] for k in ("balance", "risk_pct", "open")}, indent=2, default=str))
            cl = pd.DataFrame(s["closed"])
            if len(cl):
                print(f"closed trades {len(cl)}, win {100*(cl.r>0).mean():.0f}%, total {cl.r.sum():+.2f}R")
        elif sub == "update":
            P.local_update()
            print("ledger updated")
        elif sub == "scan":
            # Paper-trade ONLY setups whose historical verdict is TAKE. Everything is logged.
            for sym in A.INSTRUMENTS:
                for v in VARIANTS:
                    r = A.check(sym, v, with_flow=False)
                    s, vd = r.get("setup"), r.get("verdict", {})
                    if not (s and s["fresh"]):
                        continue
                    print(f"{sym} {v}: {s['direction']} -> {vd.get('verdict')} ({vd.get('why')})")
                    if vd.get("verdict") != "TAKE" and not (a.forward_test and v.startswith("D1")):
                        continue
                    d = 1 if s["direction"] == "LONG" else -1
                    if a.demo:
                        print(P.demo_open(sym, d, s["stop"], s["target"], a.risk_usdt))
                    else:
                        print(P.local_open(sym, d, s["entry"], s["stop"], s["target"],
                                           note=f"{v} | verdict {vd.get('verdict')} | score {s['score']}"))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
