"""Forward-test leg 'ptrend4h_ls' (added 16 Dec 2026): paper only, never real orders.

4h trend following on BTC/ETH/SOL/BNB/XRP with bear-market shorts (trend_growth/REPORT_GROWTH.md):
  long : a completed 4h close above the highest high of the previous 120 4h bars (about 20 days)
  short: a completed 4h close below the lowest low of the previous 120 4h bars, ONLY while BTC's last
         completed DAILY close is below its 200-day SMA
  stop : 3 x ATR(20 on 4h) from the signal close, trailed from the best close since entry
Backtest 2018-26 after fees + funding, 0.5% risk: every calendar year positive, ~20%/yr, max DD -13%,
all 60 nearby settings positive. The shorts alone are NOT significant (+0.17R, CI -0.03..+0.39).
The 120-bar setting was seen on 2021-26 before, so this is a CANDIDATE until ~60-80 live paper trades.
"""
from __future__ import annotations

import pandas as pd

from . import paper as P
from .data import fetch_bingx
from .smc import atr

SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]
N_BARS, ATR_K, STRAT = 120, 3.0, "ptrend4h_ls"


def _h4(sym: str) -> pd.DataFrame:
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=70)).strftime("%Y-%m-%d")
    return fetch_bingx(sym, "4h", start=start, cache=False).iloc[:-1]  # completed candles only


def btc_bear() -> bool:
    """True when BTC's last completed daily close is below its 200-day SMA."""
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=320)).strftime("%Y-%m-%d")
    d = fetch_bingx("BTC-USDT", "1d", start=start, cache=False).iloc[:-1]
    if len(d) < 200:
        raise RuntimeError(f"only {len(d)} BTC daily candles, need 200 for the regime filter")
    return bool(d.close.iloc[-1] < d.close.rolling(200).mean().iloc[-1])


def signal(d: pd.DataFrame, bear: bool) -> dict | None:
    """Signal on the last completed 4h candle, or None."""
    if len(d) < N_BARS + 21:
        return None
    c = float(d.close.iloc[-1])
    hi = float(d.high.iloc[-N_BARS - 1:-1].max())
    lo = float(d.low.iloc[-N_BARS - 1:-1].min())
    a = float(atr(d, 20).iloc[-1])
    if c > hi:
        return dict(direction=1, close=c, stop=c - ATR_K * a, level=hi)
    if bear and c < lo:
        return dict(direction=-1, close=c, stop=c + ATR_K * a, level=lo)
    return None


def _open_pos(sym: str):
    s = P._load()
    return next((p for p in s["open"] if p.get("strategy") == STRAT and p["symbol"] == sym), None)


def ptrend_ls_trail(sym: str):
    """Trailing stop for an open position of this leg: best close since entry -/+ 3 ATR(4h)."""
    p = _open_pos(sym)
    if p is None:
        return None
    d = _h4(sym)
    since = d[d.index >= pd.Timestamp(p["opened"]) - pd.Timedelta("4h")]
    if since.empty:
        return None
    a = float(atr(d, 20).iloc[-1])
    if p["direction"] == 1:
        return float(since.close.max() - ATR_K * a)
    return float(since.close.min() + ATR_K * a)


def _last_run_utc() -> pd.Timestamp | None:
    """Previous forward run (data/health.json is rewritten at the END of each run)."""
    import json
    try:
        h = json.loads((P.STATE.parent / "health.json").read_text())
        return pd.Timestamp(h["last_run_utc"], tz="UTC")
    except Exception:
        return None


def _catch_up(sym: str, d: pd.DataFrame, bear: bool, last_run: pd.Timestamp | None, log: list) -> bool:
    """PC was off: look back over 4h candles that CLOSED after the previous run (max 6 = 24h).
    A breakout there is taken late at the current price, only if price is still past the breakout level
    and the original stop was never touched. Marked 'late entry' in the note so it can be judged apart."""
    if last_run is None:
        return False
    for i in range(min(6, len(d) - N_BARS - 22), 1, -1):  # i=1 (the latest candle) is the normal path
        bar = d.index[-i]
        if bar + pd.Timedelta("4h") <= last_run:
            continue  # the bot was running when this candle closed: it already saw it
        sig = signal(d.iloc[:len(d) - i + 1], bear)
        if sig is None:
            continue
        dr = sig["direction"]
        after = d.iloc[len(d) - i + 1:]
        m = fetch_bingx(sym, "15m", start=str(bar.date()), cache=False).iloc[:-1]
        m = m[m.index >= bar + pd.Timedelta("4h")]
        if m.empty:
            return False
        lows, highs = pd.concat([after.low, m.low]), pd.concat([after.high, m.high])
        touched = (lows.min() <= sig["stop"]) if dr == 1 else (highs.max() >= sig["stop"])
        now_px = float(m.close.iloc[-1])
        still = (now_px > sig["level"]) if dr == 1 else (now_px < sig["level"])
        side = "LONG" if dr == 1 else "SHORT"
        if touched or not still:
            log.append(f"{STRAT} {sym}: missed {side} breakout of {bar} while the bot was off (no late entry: "
                       f"{'stop already hit' if touched else 'price back inside the range'})")
            return True
        pos = P.local_open(sym, dr, now_px, sig["stop"], None, opened=str(m.index[-1] + pd.Timedelta("15min")),
                           key=f"{STRAT}|{sym}|{bar}", strategy=STRAT,
                           note=f"LATE ENTRY (bot was off at the {bar} signal, signal close {sig['close']:.5g}): "
                                f"4h 120-bar breakout {side.lower()}, 3 ATR(4h) trail")
        if pos:
            log.append(f"OPEN {STRAT} {sym} {side} @ {now_px:.5g} (late: signal {sig['close']:.5g} while bot was off), "
                       f"stop {sig['stop']:.5g}")
        return True
    return False


def scan_ptrend_ls(log: list):
    try:
        bear = btc_bear()
    except Exception as e:
        bear = False
        log.append(f"{STRAT} regime error (shorts disabled this run): {e}")
    last_run = _last_run_utc()
    for sym in SYMBOLS:
        try:
            if _open_pos(sym) is not None:
                continue  # one position per coin in this leg
            d = _h4(sym)
            sig = signal(d, bear)
            if sig is None:
                _catch_up(sym, d, bear, last_run, log)
                continue
            side = "LONG" if sig["direction"] == 1 else "SHORT"
            pos = P.local_open(sym, sig["direction"], sig["close"], sig["stop"], None,
                               opened=str(d.index[-1] + pd.Timedelta("4h")),
                               key=f"{STRAT}|{sym}|{d.index[-1]}", strategy=STRAT,
                               note=f"candidate: 4h 120-bar breakout {side.lower()}, 3 ATR(4h) trail"
                                    + (", BTC<200d" if sig["direction"] == -1 else ""))
            if pos:
                log.append(f"OPEN {STRAT} {sym} {side} @ {sig['close']:.5g}, stop {sig['stop']:.5g}")
        except Exception as e:
            log.append(f"{STRAT} {sym} error: {e}")
