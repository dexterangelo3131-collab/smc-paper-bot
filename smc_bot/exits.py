"""Exit-management simulator for the 'can we reach 80% win rate' question.

Knobs (all applied to an existing CRT setup):
  target_frac : take profit at this fraction of the way to the CRT target (0.5 = halfway)
  stop_mult   : stop distance multiplier vs the CRT stop (1.5 = 50% wider)
  partial_r   : if set, close HALF at +partial_r R and move the stop to breakeven
Fees: limit entries and take-profits pay MAKER; market entries, stops and time exits pay TAKER +
slippage. A trade is a 'win' if its net R after fees is > 0 (a breakeven stop-out after fees is a loss).
If stop and a target sit inside the same 1h bar, the stop is assumed first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_exits(setups: pd.DataFrame, px1h: pd.DataFrame, hold_bars: int, target_frac: float = 1.0,
                   stop_mult: float = 1.0, partial_r: float | None = None, maker: float = 0.0002,
                   taker: float = 0.0005, slip: float = 0.0002) -> pd.DataFrame:
    h, l, c = px1h.high.to_numpy(), px1h.low.to_numpy(), px1h.close.to_numpy()
    pos = px1h.index.get_indexer(setups.entry_time)
    out = np.empty(len(setups))
    gross = np.empty(len(setups))
    kind = []
    for n, s in enumerate(setups.itertuples(index=False)):
        i, d, e = pos[n], s.direction, s.entry
        risk0 = (e - s.stop) * d
        risk = risk0 * stop_mult
        stop = e - d * risk
        tgt = e + d * (s.target - e) * d * target_frac
        p_px = e + d * risk * partial_r if partial_r else None
        if p_px is not None and (p_px - tgt) * d >= 0:
            p_px = None  # partial beyond final target: ignore
        entry_fee = maker if getattr(s, "limit_fill", False) else taker + slip
        fees = entry_fee * e
        size, pnl, took_partial, how = 1.0, 0.0, False, "timeout"
        end = min(i + hold_bars, len(px1h))
        for j in range(i, end):
            hit_stop = l[j] <= stop if d == 1 else h[j] >= stop
            if hit_stop:
                pnl += size * (stop - e) * d
                fees += size * (taker + slip) * stop
                size, how = 0.0, ("be" if took_partial else "stop")
                break
            if p_px is not None and not took_partial and ((h[j] >= p_px) if d == 1 else (l[j] <= p_px)):
                pnl += 0.5 * (p_px - e) * d
                fees += 0.5 * maker * p_px
                size, took_partial, stop = 0.5, True, e
            if (h[j] >= tgt) if d == 1 else (l[j] <= tgt):
                pnl += size * (tgt - e) * d
                fees += size * maker * tgt
                size, how = 0.0, "target"
                break
        if size > 0:
            x = c[end - 1]
            pnl += size * (x - e) * d
            fees += size * (taker + slip) * x
        gross[n] = pnl / risk
        out[n] = (pnl - fees) / risk
        kind.append(how)
    res = setups.reset_index(drop=True).copy()
    res["r"], res["gross_r"], res["exit_kind"] = out, gross, kind
    return res


def news_follow_through(px15: pd.DataFrame, times, rr: float = 1.0, hold_bars: int = 16,
                        maker=0.0002, taker=0.0005, slip=0.0002) -> pd.DataFrame:
    """Enter at the close of the first 15m candle after a release, in its direction; stop at that
    candle's opposite extreme; target rr x risk; time exit after hold_bars 15m bars."""
    idx = px15.index
    o, h, l, c = (px15[k].to_numpy() for k in ("open", "high", "low", "close"))
    rows = []
    for t in times:
        i = idx.searchsorted(t)
        if i >= len(idx) - hold_bars - 2 or idx[i] != t:
            continue
        d = int(np.sign(c[i] - o[i]))
        if d == 0:
            continue
        e = c[i]
        stop = l[i] if d == 1 else h[i]
        risk = (e - stop) * d
        if risk <= 0:
            continue
        tgt = e + d * risk * rr
        fees, pnl, how = (taker + slip) * e, None, "timeout"
        for j in range(i + 1, i + 1 + hold_bars):
            if (l[j] <= stop) if d == 1 else (h[j] >= stop):
                pnl, how = (stop - e) * d, "stop"
                fees += (taker + slip) * stop
                break
            if (h[j] >= tgt) if d == 1 else (l[j] <= tgt):
                pnl, how = (tgt - e) * d, "target"
                fees += maker * tgt
                break
        if pnl is None:
            x = c[i + hold_bars]
            pnl = (x - e) * d
            fees += (taker + slip) * x
        rows.append(dict(time=t, direction=d, risk_pct=risk / e * 100, r=(pnl - fees) / risk,
                         gross_r=pnl / risk, exit_kind=how))
    return pd.DataFrame(rows)
