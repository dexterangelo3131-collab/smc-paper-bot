"""Analyst alerts (17 Dec 2026): setups pushed to Telegram from the hourly run. The user trades them by hand.

Only setups with backtest evidence are alerted, each with its honest grade:
  - SNIPER (entry now): a paper leg just opened a position. Sized for the user's $5 risk on $1,000.
  - HEADS-UP (getting close): the last completed 4h close is within 1 ATR(4h) of the 120-bar breakout level
    on BTC/ETH/SOL/BNB/XRP. Sent once per level, not every hour.
The dashboard Scanner's CRT/SMC setups across ~120 coins are NOT pushed: in the backtests they grade
losing or unproven (borrowed evidence), so a phone alert would be a nudge to take bad trades.
Paper only. Nothing here places orders.
"""
from __future__ import annotations

import re

import pandas as pd

RISK_USD, ACCOUNT = 5.0, 1000.0
U5 = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]

GRADE = {  # strategy -> (label, honest one-liner)
    ("ptrend4h_ls", 1): ("BEST EVIDENCE", "4h trend breakout long. Walk-forward 2020-26 +0.42R/trade (CI +0.24 to +0.63) "
                                          "after fees. Most trades lose small; a few long trends pay for them. Still a live candidate."),
    ("ptrend4h_ls", -1): ("UNPROVEN HEDGE", "Bear-market short (BTC < 200d). Shorts alone: CI spans zero. A crash hedge, not an edge."),
    ("ptrend4h", 1): ("BEST EVIDENCE", "4h trend breakout long (long-only leg). Same evidence as the 4h trend system."),
    ("ptrend", 1): ("A+", "Daily 20-day breakout. Walk-forward 2021-26 +0.72R (CI +0.20 to +1.40), lumpy: top 5 trades = 77% of profit."),
    ("trend", 1): ("OLD LEG", "20d breakout, 4 ATR trail. Flat in 2026. Logged for comparison only."),
    ("ltf_sweep", 1): ("RESEARCH ONLY", "Your 4h trend + 15m sweep->CHoCH model. Backtest +0.85R but 19% win, 30-loss streaks, "
                                        "-46% drawdown in the stress test. Not for real money."),
    ("m15", 1): ("LOSING - DON'T TAKE", "1H CRT + 15m FVG. -0.13R/trade after fees on 1m data. Logged only to measure it."),
}
_OPEN = re.compile(r"^OPEN (\S+) (\S+) (LONG|SHORT) @ ([\d.eE+-]+).*?stop ([\d.eE+-]+)")


def _grade(strategy: str, direction: int) -> tuple[str, str]:
    return GRADE.get((strategy, direction)) or GRADE.get((strategy, 1)) or ("UNGRADED", "No evidence on file.")


def size(entry: float, stop: float) -> str:
    risk = abs(entry - stop)
    if risk <= 0:
        return ""
    qty = RISK_USD / risk
    notional = qty * entry
    return (f"Size for ${RISK_USD:.0f} risk: {qty:.4g} units = ${notional:,.0f} notional "
            f"(~{notional / ACCOUNT:.1f}x on ${ACCOUNT:,.0f}), stop {risk / entry * 100:.2f}% away, no fixed target: trail it.")


KIND = {("ptrend4h_ls", 1): "trend4h", ("ptrend4h_ls", -1): "trend4h_short", ("ptrend4h", 1): "trend4h",
        ("ptrend", 1): "aplus", ("ltf_sweep", 1): "ltf", ("ltf_sweep", -1): "ltf", ("trend", 1): "trend_old"}
MODEL = {"trend4h": "4h 120-bar breakout, 3 ATR(4h) trail, no fixed target",
         "trend4h_short": "4h 120-bar breakdown, BTC < 200d, 3 ATR(4h) trail",
         "aplus": "daily 20-day breakout, 3 ATR trail", "ltf": "4h trend bias + 15m sweep->CHoCH, hold the trend",
         "trend_old": "daily 20d breakout, 4 ATR trail"}


def entry_cards(log: list[str]) -> list[str]:
    """Signals found by the trend / sweep models this run (the silent paper ledger logs them as OPEN lines)
    turned into analyst briefs. m15 (losing) is not alerted: the 1H CRT is covered by the CRT scan."""
    from . import sniper_models as SM
    out = []
    for line in log:
        m = _OPEN.match(line)
        if not m:
            continue
        strat, sym, side, entry, stop = m.group(1), m.group(2), m.group(3), float(m.group(4)), float(m.group(5))
        kind = KIND.get((strat, 1 if side == "LONG" else -1))
        if kind is None:
            continue
        late = "late" in line.lower()
        chk = {"trend4h": [(True, "4h candle CLOSED beyond the 120-bar range (not a wick)")],
               "trend4h_short": [(True, "4h candle CLOSED below the 120-bar range"), (True, "BTC daily below its 200-day average")],
               "aplus": [(True, "daily candle CLOSED above the 20-day high")],
               "ltf": [(True, "4h trend state agrees"), (True, "15m liquidity sweep"), (True, "15m CHoCH after the sweep")],
               "trend_old": [(True, "daily close above the 20-day high")]}[kind]
        if late:
            chk.append((False, "signal fired while the scanner was offline: price has moved since"))
        name = sym.replace("-USDT", "")
        out.append(SM.brief(kind, sym, name, None, side, entry, stop, pd.Timestamp.now(tz="UTC"), MODEL[kind], chk,
                            chart=dict(tf="4h", targets=[])))
    return out


def heads_up(h4: dict[str, pd.DataFrame], bear: bool, seen: dict, n_bars: int = 120, within_atr: float = 1.0) -> list[str]:
    """4h close within `within_atr` ATR of the 120-bar high (or low, when shorts are on). Once per level."""
    from .smc import atr
    out = []
    for sym, d in h4.items():
        if len(d) < n_bars + 21:
            continue
        c = float(d.close.iloc[-1])
        a = float(atr(d, 20).iloc[-1])
        hi = float(d.high.iloc[-n_bars:].max())
        lo = float(d.low.iloc[-n_bars:].min())
        name = sym.replace("-USDT", "")
        sides = [(1, hi)] + ([(-1, lo)] if bear else [])
        for dr, lvl in sides:
            dist = (lvl - c) * dr / a if a > 0 else 99
            key = f"{sym}|{dr}"
            if 0 < dist <= within_atr:
                if seen.get(key) == round(lvl, 8):
                    continue
                seen[key] = round(lvl, 8)
                label, why = _grade("ptrend4h_ls", dr)
                side, word = ("LONG", "above") if dr == 1 else ("SHORT", "below")
                out.append(f"HEADS-UP [{label}] {name}: {dist:.1f} ATR from a 4h breakout {side}.\n"
                           f"Trigger: a 4h candle CLOSING {word} {lvl:.5g} (now {c:.5g}). Invalidation would be ~{3 * a:.5g} "
                           f"away (3 ATR). Nothing to do yet: a wick through is not a close.\nEvidence: {why}")
            elif dist > 2 * within_atr:
                seen.pop(key, None)  # moved away: a later approach alerts again
    return out


def run(log: list[str], seen: dict, models_seen: dict | None = None) -> list[str]:
    """All analyst messages for this run, best evidence first. Never raises."""
    msgs = []
    try:
        msgs += entry_cards(log)
    except Exception as e:
        msgs.append(f"sniper error (entries): {e}")
    try:
        msgs += _live_heads_up(seen)
    except Exception as e:
        print(f"sniper heads-up skipped: {e}")
    if models_seen is not None:
        try:
            from . import sniper_models as SM
            msgs += SM.run(models_seen)
        except Exception as e:
            print(f"sniper models skipped: {e}")
    return msgs


def _live_heads_up(seen: dict) -> list[str]:
    from .forward_ptrend_ls import _h4, btc_bear
    return heads_up({s: _h4(s) for s in U5}, btc_bear(), seen)
