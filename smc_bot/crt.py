"""Candle Range Theory (CRT).

Model (as commonly taught; there is no single canonical source):
  Candle 1 (reference) defines a range: its high and low.
  Candle 2 trades beyond ONE side of that range (takes the liquidity resting there) and
  CLOSES back inside the range.
  Expectation: price delivers to the OPPOSITE side of candle 1's range.
    Bearish CRT: c2.high > c1.high and c1.low < c2.close < c1.high, target c1.low, stop above c2.high.
    Bullish CRT: mirror.
  Candle 2 that takes BOTH sides (outside bar) is ambiguous and skipped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def crt_signals(htf: pd.DataFrame, stop_buffer_frac: float = 0.0) -> pd.DataFrame:
    o, h, l, c = (htf[k].to_numpy() for k in ("open", "high", "low", "close"))
    rows = []
    for k in range(1, len(htf)):
        r = k - 1
        took_hi, took_lo = h[k] > h[r], l[k] < l[r]
        if took_hi and took_lo:
            continue
        inside = l[r] < c[k] < h[r]
        if not inside:
            continue
        if took_hi:
            d, stop, target, swept = -1, h[k] * (1 + stop_buffer_frac), l[r], h[r]
        elif took_lo:
            d, stop, target, swept = 1, l[k] * (1 - stop_buffer_frac), h[r], l[r]
        else:
            continue
        rows.append(dict(sweep_bar=htf.index[k], ref_bar=htf.index[r], direction=d,
                         ref_high=h[r], ref_low=l[r], sweep_high=h[k], sweep_low=l[k],
                         sweep_close=c[k], swept_level=swept, stop=stop, target=target))
    return pd.DataFrame(rows)


def latest_crt_state(htf: pd.DataFrame) -> dict:
    """Describe the most recent CLOSED candle pair for the live checklist."""
    if len(htf) < 2:
        return {}
    sig = crt_signals(htf.iloc[-2:])
    ref = htf.iloc[-2]
    last = htf.iloc[-1]
    base = dict(ref_bar=str(htf.index[-2]), ref_high=float(ref.high), ref_low=float(ref.low),
                last_bar=str(htf.index[-1]), last_close=float(last.close))
    if len(sig):
        s = sig.iloc[0].to_dict()
        base.update(signal="bullish" if s["direction"] == 1 else "bearish",
                    target=float(s["target"]), stop=float(s["stop"]))
    else:
        base.update(signal=None)
    return base
