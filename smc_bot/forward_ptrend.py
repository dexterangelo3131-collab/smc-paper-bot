"""Forward-test leg 'ptrend' (added 16 Dec 2026): the A+ setup, paper only.

20-day breakout, 3x ATR(20) trailing stop, long only, on BTC/ETH/SOL/BNB/XRP. It is the only family
whose walk-forward (2021-2026) after-fee-and-funding expectancy CI is above zero
(n=138, +0.72R, 95% CI +0.20 to +1.40R; see REPORT_OVERNIGHT.md). Kept separate from the original
'trend' leg (4x ATR) so the two can be compared on fresh data.

Leg 'ptrend4h': the same 20-day breakout measured on 4-hour candles (120 bars) with a 3x ATR(20 x 4h)
trailing stop. More trades (~50/yr on 5 coins). Walk-forward 2021-26 passed (n=483, +0.46R, CI +0.21
to +0.73R) but this exact setting was picked after seeing those years, so it is a CANDIDATE, not A+.
"""
from __future__ import annotations

import pandas as pd

from . import paper as P
from . import strategies as ST
from .data import fetch_bingx

PTREND_SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"]
N_ENTRY, ATR_K = 20, 3.0


def _daily(sym: str) -> pd.DataFrame:
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    return fetch_bingx(sym, "1d", start=start, cache=False).iloc[:-1]  # completed candles only


def _h4(sym: str) -> pd.DataFrame:
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=70)).strftime("%Y-%m-%d")
    return fetch_bingx(sym, "4h", start=start, cache=False).iloc[:-1]


def ptrend4h_trail(sym: str):
    _, st = ST.trend_breakout(_h4(sym), 120, ATR_K, long_only=True, return_open=True)
    return st.get("trailing_stop") if st else None


def scan_ptrend4h(log: list):
    for sym in PTREND_SYMBOLS:
        try:
            d = _h4(sym)
            _, st = ST.trend_breakout(d, 120, ATR_K, long_only=True, return_open=True)
            if str(st.get("status", "")).startswith("NEW ENTRY"):
                pos = P.local_open(sym, 1, st["close"], st["initial_stop"], None,
                                   opened=str(d.index[-1] + pd.Timedelta("4h")),
                                   key=f"ptrend4h|{sym}|{d.index[-1]}", strategy="ptrend4h",
                                   note="candidate: 20d breakout on 4h bars, 3 ATR(4h) trail")
                if pos:
                    log.append(f"OPEN ptrend4h {sym} LONG @ {st['close']:.5g}, stop {st['initial_stop']:.5g}")
        except Exception as e:
            log.append(f"ptrend4h {sym} error: {e}")


def ptrend_trail(sym: str):
    _, st = ST.trend_breakout(_daily(sym), N_ENTRY, ATR_K, long_only=True, return_open=True)
    return st.get("trailing_stop") if st else None


def scan_ptrend(log: list):
    for sym in PTREND_SYMBOLS:
        try:
            d = _daily(sym)
            _, st = ST.trend_breakout(d, N_ENTRY, ATR_K, long_only=True, return_open=True)
            if str(st.get("status", "")).startswith("NEW ENTRY"):
                pos = P.local_open(sym, 1, st["close"], st["initial_stop"], None,
                                   opened=str(d.index[-1] + pd.Timedelta("1D")),
                                   key=f"ptrend|{sym}|{d.index[-1].date()}", strategy="ptrend",
                                   note="A+: 20d breakout, 3 ATR trail")
                if pos:
                    log.append(f"OPEN ptrend {sym} LONG @ {st['close']:.5g}, stop {st['initial_stop']:.5g}")
        except Exception as e:
            log.append(f"ptrend {sym} error: {e}")
