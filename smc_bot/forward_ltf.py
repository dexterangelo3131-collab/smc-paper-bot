"""Forward-test leg 'ltf_sweep' (added 17 Dec 2026): paper only, never real orders.

The user's model, in the form that tested positive (trend_growth/REPORT_GROWTH.md, "your model"):
  bias   : the 4h trend system's state (long after a close above the prior 120-bar high; short after a
           close below the prior 120-bar low while BTC's daily close < its 200d SMA; exits on a 3 x ATR(4h)
           trailing stop). Flat state = no trades.
  entry  : 15m, in the bias direction only: a candle sweeps the prior 20-bar low (long) / high (short),
           then within 8 bars a close breaks the swing high / low of the 5 bars before the sweep (CHoCH).
           Enter at the next 15m open, stop 0.05% beyond the sweep extreme.
  exit   : the stop, or the 4h trend state ending (no fixed target).
Backtest 2021-26 after fees+funding: 749 trades, 19% win, +0.85R avg, longest losing streak 30, DD -27%
at 0.5% risk. Profit comes from a few 10R+ runners. CANDIDATE until ~150+ live paper trades.
The hourly run checks the last 4 closed 15m bars, so entries are recorded at the rule's own fill price.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import paper as P
from .data import fetch_bingx
from .smc import atr

SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]
STRAT = "ltf_sweep"
N4, K4, L, SWING, W = 120, 3.0, 20, 5, 8


def _btc_bear_series() -> pd.Series:
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=500)).strftime("%Y-%m-%d")
    d = fetch_bingx("BTC-USDT", "1d", start=start, cache=False).iloc[:-1]
    b = d.close < d.close.rolling(200).mean()
    b.index = b.index + pd.Timedelta("1D")  # usable once the day has closed
    return b


def trend_state(sym: str, bear: pd.Series) -> pd.Series:
    """+1/-1/0 position of the 4h trend system, indexed by the time each 4h bar CLOSES."""
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=240)).strftime("%Y-%m-%d")
    d = fetch_bingx(sym, "4h", start=start, cache=False).iloc[:-1]
    c = d.close.values
    a = atr(d, 20).values
    hh = d.high.rolling(N4).max().shift(1).values
    ll = d.low.rolling(N4).min().shift(1).values
    closes = d.index + pd.Timedelta("4h")
    bv = bear.reindex(bear.index.union(closes)).ffill().reindex(closes).fillna(False).values
    st = np.zeros(len(d)); pos = 0; stop = ext = 0.0
    for i in range(len(d)):
        if pos:
            ext = max(ext, c[i]) if pos == 1 else min(ext, c[i])
            stop = max(stop, ext - K4 * a[i]) if pos == 1 else min(stop, ext + K4 * a[i])
            if (pos == 1 and c[i] < stop) or (pos == -1 and c[i] > stop):
                pos = 0
        if not pos and not np.isnan(hh[i]) and not np.isnan(a[i]):
            if c[i] > hh[i]:
                pos, ext, stop = 1, c[i], c[i] - K4 * a[i]
            elif c[i] < ll[i] and bv[i]:
                pos, ext, stop = -1, c[i], c[i] + K4 * a[i]
        st[i] = pos
    return pd.Series(st, closes)


def sweep_signals(d: pd.DataFrame) -> list[tuple[int, int, float]]:
    """(confirm_bar, direction, sweep_extreme) for sweep -> CHoCH patterns on closed 15m bars."""
    h, l, c = d.high.values, d.low.values, d.close.values
    lo_L = pd.Series(l).rolling(L).min().shift(1).values
    hi_L = pd.Series(h).rolling(L).max().shift(1).values
    sw_hi = pd.Series(h).rolling(SWING).max().shift(1).values
    sw_lo = pd.Series(l).rolling(SWING).min().shift(1).values
    out, n, i = [], len(d), L + SWING
    while i < n:
        got = False
        if l[i] < lo_L[i]:
            lvl, ext = sw_hi[i], l[i]
            for j in range(i, min(i + W, n)):
                ext = min(ext, l[j])
                if c[j] > lvl:
                    out.append((j, 1, ext)); i = j + 1; got = True; break
        elif h[i] > hi_L[i]:
            lvl, ext = sw_lo[i], h[i]
            for j in range(i, min(i + W, n)):
                ext = max(ext, h[j])
                if c[j] < lvl:
                    out.append((j, -1, ext)); i = j + 1; got = True; break
        if not got:
            i += 1
    return out


def _state_at(st: pd.Series, t: pd.Timestamp) -> int:
    s = st[st.index <= t]
    return int(s.iloc[-1]) if len(s) else 0


def _open_pos(sym: str):
    return next((p for p in P._load()["open"] if p.get("strategy") == STRAT and p["symbol"] == sym), None)


def ltf_trail(sym: str):
    """No trailing: exit when the 4h trend state no longer matches the position (stop moved to the last close)."""
    p = _open_pos(sym)
    if p is None:
        return None
    st = trend_state(sym, _btc_bear_series())
    if _state_at(st, pd.Timestamp.now(tz="UTC")) == p["direction"]:
        return None
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)).strftime("%Y-%m-%d")
    last = float(fetch_bingx(sym, "15m", start=start, cache=False).iloc[:-1].close.iloc[-1])
    return last  # paper engine tightens the stop to here -> closes on the next 15m bar


def scan_ltf(log: list):
    try:
        bear = _btc_bear_series()
    except Exception as e:
        log.append(f"{STRAT} regime error (skipped this run): {e}")
        return
    for sym in SYMBOLS:
        try:
            if _open_pos(sym) is not None:
                continue
            st = trend_state(sym, bear)
            start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            d = fetch_bingx(sym, "15m", start=start, cache=False)
            closed = d.iloc[:-1]
            for j, dr, ext in sweep_signals(closed):
                if j < len(closed) - 4 or j + 1 >= len(d):
                    continue  # only patterns confirmed in the last hour
                if _state_at(st, closed.index[j] + pd.Timedelta("15min")) != dr:
                    continue
                entry = float(d.open.iloc[j + 1])
                stop = ext * (1 - 0.0005 * dr)
                if (entry - stop) * dr / entry < 0.0015:
                    continue
                side = "LONG" if dr == 1 else "SHORT"
                pos = P.local_open(sym, dr, entry, stop, None, opened=str(d.index[j + 1]),
                                   key=f"{STRAT}|{sym}|{closed.index[j]}", strategy=STRAT,
                                   note=f"candidate: 4h trend bias + 15m sweep->CHoCH {side.lower()}, hold until 4h trend ends")
                if pos:
                    log.append(f"OPEN {STRAT} {sym} {side} @ {entry:.5g}, stop {stop:.5g}")
                break
        except Exception as e:
            log.append(f"{STRAT} {sym} error: {e}")
