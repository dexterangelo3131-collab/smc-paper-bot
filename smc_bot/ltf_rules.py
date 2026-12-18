"""The user's own lower-timeframe model (from their SMC/ICT rule sheet), as a testable engine.

  1. 4H bias = 4H market structure (BOS/CHoCH direction). Prefer trades with it.
  2. No trade in mid-range: skip if price sits in the middle band of the 4H dealing range.
  3. M15: a liquidity sweep (wick beyond a confirmed 15m swing high/low = BSL/SSL, close back inside).
  4. M5: a CHoCH with DISPLACEMENT (the breaking candle's body >= k x the median body of the last 20).
  5. Entry on the RETEST of the broken 5m level (a resting limit placed only after the CHoCH).
  6. Stop beyond the sweep extreme; skip if the stop is wider than max_stop_pct (their "30 pips").
  7. TP1 at 1R takes half and moves the stop to breakeven; TP2 at tp2_r.
  8. Only during London / New York killzones (optional), cancel if TP1 trades before the fill.
All levels are causal: every swing is used only after its confirmation bar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import smc
from .data import resample

KILLZONES_UTC = (7, 8, 9, 12, 13, 14)  # 3-6 PM and 8-11 PM PHT (winter / non-DST)


@dataclass
class LtfParams:
    max_stop_pct: float = 0.6
    disp_k: float = 1.5
    tp2_r: float = 2.0
    bias_only: bool = True
    killzone_only: bool = True
    midrange_skip: float = 0.10       # skip if |pd - 0.5| < this (0.10 -> the 40-60% band)
    arm_bars: int = 12                # 5m bars a sweep stays valid waiting for the CHoCH
    fill_bars: int = 12               # 5m bars to get the retest fill
    hold_bars: int = 48               # 4h time stop after fill
    maker: float = 0.0002
    taker: float = 0.0005
    slip: float = 0.0002


def _confirmed_swings_mapped(df_hi: pd.DataFrame, n: int, base_index: pd.DatetimeIndex, tf: str):
    """Swings of a higher-TF frame, mapped to the base-index position where each becomes known."""
    sw = smc.swings(df_hi, n)
    close_times = df_hi.index + pd.Timedelta(tf)
    out = []
    for s in sw:
        t_known = close_times[s.confirmed_at]
        out.append((base_index.searchsorted(t_known), s.price, s.kind))
    out.sort()
    return out


def prepare(px5: pd.DataFrame) -> dict:
    """Heavy, parameter-independent precomputation (do once per instrument)."""
    h4 = resample(px5, "4h")
    m15 = resample(px5, "15min")
    st4 = smc.structure(h4, 2)
    # 4H state known at each 5m bar: use the last CLOSED 4H candle
    pos4 = (h4.index + pd.Timedelta("4h")).searchsorted(px5.index, side="right") - 1
    pos4 = np.clip(pos4, -1, len(h4) - 1)
    trend = np.where(pos4 >= 0, st4.trend[np.maximum(pos4, 0)], 0)
    rlo = np.where(pos4 >= 0, st4.last_low[np.maximum(pos4, 0)], np.nan)
    rhi = np.where(pos4 >= 0, st4.last_high[np.maximum(pos4, 0)], np.nan)
    # 15m sweeps, known at the close of the 15m candle -> mapped to the next 5m bar
    sw15 = smc.sweeps(m15, 2, lookback=96)
    sweep_events = []
    m15_close_pos = px5.index.searchsorted(m15.index + pd.Timedelta("15min"))
    for k in np.nonzero(sw15.sweep_dir.to_numpy())[0]:
        d = int(sw15.sweep_dir.iat[k])
        ext = m15.low.iat[k] if d == 1 else m15.high.iat[k]
        sweep_events.append((int(m15_close_pos[k]), d, float(ext)))
    st5 = smc.structure(px5, 2)
    body = (px5.close - px5.open).abs()
    med_body = body.rolling(20).median().shift(1).to_numpy()
    ev5 = [(e.idx, e.direction, e.level, body.iat[e.idx] / med_body[e.idx] if med_body[e.idx] > 0 else 0)
           for e in st5.events]
    return dict(trend=trend, rlo=rlo, rhi=rhi, sweeps=sweep_events, ev5=ev5)


def run(px5: pd.DataFrame, pre: dict, p: LtfParams, pending: list | None = None) -> pd.DataFrame:
    """pending: if a list is passed, setups that are ARMED (CHoCH done, limit at the retest level) but not yet
    filled at the last bar are appended to it, so a live scanner can alert before the fill."""
    o, h, l, c = (px5[k].to_numpy() for k in ("open", "high", "low", "close"))
    hours = px5.index.hour.to_numpy()
    N = len(px5)
    ev5 = pre["ev5"]
    ev_i = np.array([e[0] for e in ev5]) if ev5 else np.array([], dtype=int)
    trades = []
    busy_until = -1
    for (i_known, d, ext) in pre["sweeps"]:
        if i_known >= N - 2 or i_known <= busy_until:
            continue
        tr = pre["trend"][i_known]
        if p.bias_only and tr != d:
            continue
        if p.killzone_only and hours[i_known] not in KILLZONES_UTC:
            continue
        pdz = smc.premium_discount(c[i_known - 1], pre["rlo"][i_known], pre["rhi"][i_known])
        if p.midrange_skip and np.isfinite(pdz) and abs(pdz - 0.5) < p.midrange_skip:
            continue
        # 4. first 5m CHoCH/BOS in direction d with displacement, within arm window
        a, b = np.searchsorted(ev_i, i_known), np.searchsorted(ev_i, i_known + p.arm_bars)
        chosen = None
        for e in ev5[a:b]:
            if e[1] == d:
                if e[3] >= p.disp_k:
                    chosen = e
                break  # first structure shift decides; no displacement -> setup dead
        if chosen is None:
            continue
        j, _, level, _ = chosen
        # invalidated if the sweep extreme was taken before the CHoCH
        if (d == 1 and l[i_known:j + 1].min() < ext) or (d == -1 and h[i_known:j + 1].max() > ext):
            continue
        entry, stop = level, ext * (1 - 0.0002 * d)
        risk = (entry - stop) * d
        if risk <= 0 or risk / entry * 100 > p.max_stop_pct:
            continue
        tp1, tp2 = entry + d * risk, entry + d * risk * p.tp2_r
        # 5. retest fill
        fill, cancelled = None, False
        for k in range(j + 1, min(j + 1 + p.fill_bars, N)):
            if (d == 1 and h[k] >= tp1) or (d == -1 and l[k] <= tp1):
                cancelled = True
                break  # ran without us: cancel
            if (d == 1 and l[k] <= entry) or (d == -1 and h[k] >= entry):
                fill = k
                break
        if fill is None:
            if pending is not None and not cancelled and j + 1 + p.fill_bars > N:
                pending.append(dict(armed_time=px5.index[j] + (px5.index[1] - px5.index[0]), direction=d, entry=entry,
                                    stop=stop, tp1=tp1, tp2=tp2, risk_pct=risk / entry * 100, pd=pdz,
                                    sweep_time=px5.index[i_known], sweep_ext=ext, disp=float(chosen[3]),
                                    expires=px5.index[min(j + p.fill_bars, N - 1)] + (px5.index[1] - px5.index[0]) *
                                    (j + 1 + p.fill_bars - N)))
            continue
        # 6-7. manage
        size, pnl, fees, partial, how = 1.0, 0.0, p.maker * entry, False, "timeout"
        cur_stop = stop
        end = min(fill + p.hold_bars, N)
        k_last = end - 1
        for k in range(fill, end):
            if (d == 1 and l[k] <= cur_stop) or (d == -1 and h[k] >= cur_stop):
                pnl += size * (cur_stop - entry) * d
                fees += size * (p.taker + p.slip) * cur_stop
                size, how, k_last = 0.0, "be" if partial else "stop", k
                break
            if not partial and ((d == 1 and h[k] >= tp1) or (d == -1 and l[k] <= tp1)):
                if p.tp2_r <= 1.0:
                    pnl += (tp1 - entry) * d
                    fees += p.maker * tp1
                    size, how, k_last = 0.0, "tp1", k
                    break
                pnl += 0.5 * (tp1 - entry) * d
                fees += 0.5 * p.maker * tp1
                size, partial, cur_stop = 0.5, True, entry
            if partial and ((d == 1 and h[k] >= tp2) or (d == -1 and l[k] <= tp2)):
                pnl += size * (tp2 - entry) * d
                fees += size * p.maker * tp2
                size, how, k_last = 0.0, "tp2", k
                break
        if size > 0:
            pnl += size * (c[end - 1] - entry) * d
            fees += size * (p.taker + p.slip) * c[end - 1]
        busy_until = k_last
        trades.append(dict(entry_time=px5.index[fill], direction=d, entry=entry, stop=stop,
                           risk_pct=risk / entry * 100, r=(pnl - fees) / risk, gross_r=pnl / risk,
                           exit_kind=how, with_bias=bool(tr == d), hour=int(hours[i_known]), pd=pdz,
                           sweep_time=px5.index[i_known]))
    return pd.DataFrame(trades)
