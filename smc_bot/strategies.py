"""Non-SMC strategies, each tested the same way: next-bar execution, BingX fees, trade-level stats.

  trend_breakout   : Donchian breakout + ATR trailing stop (time-series momentum / trend following)
  mean_reversion   : buy after an extreme down day (in ATRs), exit on bounce / time / stop
  asian_breakout   : break of the 00:00-07:00 UTC range during London/NY, optional squeeze filter
  funding_carry    : delta-neutral long spot / short perp while funding is positive
Each function returns a DataFrame of trades with columns entry_time, exit_time, direction, ret (net
fractional return on the position), r (net return in units of initial risk, when a stop exists).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import resample
from .smc import atr

TAKER, MAKER = 0.0005, 0.0002


def efficiency_ratio(close: pd.Series, n: int = 20) -> pd.Series:
    """Kaufman ER: |net move| / sum of |moves|. ~1 = clean trend, ~0 = chop."""
    net = (close - close.shift(n)).abs()
    path = close.diff().abs().rolling(n).sum()
    return net / path


def trend_breakout(d: pd.DataFrame, n_entry: int = 55, atr_k: float = 3.0, long_only: bool = True,
                   slip: float = 0.0002, regime_er: float | None = None, return_open: bool = False):
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(d, 20).to_numpy()
    hi_n = d.high.rolling(n_entry).max().shift(1).to_numpy()
    lo_n = d.low.rolling(n_entry).min().shift(1).to_numpy()
    er = efficiency_ratio(d.close).to_numpy() if regime_er else None
    cost = TAKER + slip
    trades, pos, i_e, e, stop, ext, risk = [], 0, 0, 0.0, 0.0, 0.0, 0.0
    for i in range(n_entry + 21, len(d) - 1):
        if pos != 0:
            ext = max(ext, c[i]) if pos == 1 else min(ext, c[i])
            stop = max(stop, ext - atr_k * a[i]) if pos == 1 else min(stop, ext + atr_k * a[i])
            if (pos == 1 and c[i] < stop) or (pos == -1 and c[i] > stop):
                x = o[i + 1]
                ret = (x / e - 1) * pos - cost * 2
                trades.append((d.index[i_e], d.index[i + 1], pos, ret, ret / risk))
                pos = 0
            continue
        ok = er is None or er[i] >= regime_er
        sig = 1 if c[i] > hi_n[i] else (-1 if (c[i] < lo_n[i] and not long_only) else 0)
        if sig and ok:
            pos, i_e, e = sig, i + 1, o[i + 1]
            ext = c[i]
            stop = c[i] - sig * atr_k * a[i]
            risk = abs(e - stop) / e
    df = pd.DataFrame(trades, columns=["entry_time", "exit_time", "direction", "ret", "r"])
    if not return_open:
        return df
    i = len(d) - 1
    state = None
    if pos != 0:
        ext = max(ext, c[i]) if pos == 1 else min(ext, c[i])
        stop = max(stop, ext - atr_k * a[i]) if pos == 1 else min(stop, ext + atr_k * a[i])
        state = dict(status="IN POSITION", side="LONG" if pos == 1 else "SHORT", since=str(d.index[i_e].date()),
                     entry=e, trailing_stop=stop, open_pnl_pct=(c[i] / e - 1) * 100 * pos)
    else:
        sig = 1 if c[i] > d.high.iloc[-n_entry - 1:-1].max() else 0
        state = dict(status="NEW ENTRY SIGNAL: buy next open" if sig else "flat, waiting",
                     breakout_level=float(d.high.iloc[-n_entry:].max()), close=float(c[i]),
                     initial_stop=float(c[i] - atr_k * a[i]) if sig else None)
    return df, state


def mean_reversion(d: pd.DataFrame, k: float = 2.0, hold: int = 5, stop_k: float = 2.0,
                   long_only: bool = True, slip: float = 0.0002, regime_er_max: float | None = None) -> pd.DataFrame:
    o, h, l, c = (d[k_].to_numpy() for k_ in ("open", "high", "low", "close"))
    a = atr(d, 20).to_numpy()
    ma5 = d.close.rolling(5).mean().to_numpy()
    er = efficiency_ratio(d.close).to_numpy() if regime_er_max else None
    cost = TAKER + slip
    trades = []
    i = 25
    while i < len(d) - hold - 2:
        move = c[i] - c[i - 1]
        sig = 1 if move < -k * a[i - 1] else (-1 if (move > k * a[i - 1] and not long_only) else 0)
        if sig == 0 or (er is not None and er[i] > regime_er_max):
            i += 1
            continue
        e = o[i + 1]
        stop = e - sig * stop_k * a[i]
        risk = abs(e - stop) / e
        x, j_exit = None, None
        for j in range(i + 1, min(i + 1 + hold, len(d) - 1)):
            if (sig == 1 and l[j] <= stop) or (sig == -1 and h[j] >= stop):
                x, j_exit = stop, j
                break
            if (sig == 1 and c[j] > ma5[j]) or (sig == -1 and c[j] < ma5[j]):
                x, j_exit = o[j + 1], j + 1
                break
        if x is None:
            j_exit = min(i + 1 + hold, len(d) - 1)
            x = o[j_exit]
        ret = (x / e - 1) * sig - cost * 2
        trades.append((d.index[i + 1], d.index[j_exit], sig, ret, ret / risk))
        i = j_exit
    return pd.DataFrame(trades, columns=["entry_time", "exit_time", "direction", "ret", "r"])


def asian_breakout(px1h: pd.DataFrame, rr: float = 1.0, squeeze: bool = False, slip: float = 0.0002,
                   asia=(0, 7), trade_until: int = 16, flat_at: int = 21) -> pd.DataFrame:
    """Range = high/low of 1h bars in [asia0, asia1) UTC. First 1h CLOSE outside it before
    trade_until -> enter next open, stop at the opposite side, target rr x risk, flat at flat_at."""
    df = px1h
    hrs = df.index.hour
    day = df.index.floor("D")
    trades = []
    widths = []
    for dkey, g in df.groupby(day):
        a = g[(g.index.hour >= asia[0]) & (g.index.hour < asia[1])]
        if len(a) < asia[1] - asia[0]:
            continue
        rh, rl = a.high.max(), a.low.min()
        w = (rh - rl) / a.close.iat[-1]
        med = np.median(widths[-20:]) if len(widths) >= 20 else np.nan
        widths.append(w)
        if squeeze and not (np.isfinite(med) and w < med * 0.8):
            continue
        sess = g[(g.index.hour >= asia[1]) & (g.index.hour <= flat_at)]
        hit = None
        for k in range(len(sess) - 1):
            t = sess.index[k]
            if t.hour >= trade_until:
                break
            cl = sess.close.iat[k]
            if cl > rh:
                hit = (k, 1)
                break
            if cl < rl:
                hit = (k, -1)
                break
        if not hit:
            continue
        k, dr = hit
        e = sess.open.iat[k + 1]
        stop = rl if dr == 1 else rh
        risk = abs(e - stop)
        if risk <= 0 or (e - stop) * dr <= 0:
            continue
        tgt = e + dr * rr * risk
        x = None
        for m in range(k + 1, len(sess)):
            b = sess.iloc[m]
            if (dr == 1 and b.low <= stop) or (dr == -1 and b.high >= stop):
                x, fee_x = stop, TAKER + slip
                break
            if (dr == 1 and b.high >= tgt) or (dr == -1 and b.low <= tgt):
                x, fee_x = tgt, MAKER
                break
        if x is None:
            x, fee_x = sess.close.iat[-1], TAKER + slip
        ret = (x / e - 1) * dr - (TAKER + slip) - fee_x
        trades.append((sess.index[k + 1], dr, ret, ret / (risk / e)))
    return pd.DataFrame(trades, columns=["entry_time", "direction", "ret", "r"])


def funding_carry(funding: pd.Series, lookback: int = 21, threshold: float = 0.0001,
                  fee_leg: float = MAKER, legs: int = 2) -> dict:
    """Short perp + long spot (delta neutral) whenever the trailing average funding (per 8h) is above
    threshold; earn the NEXT funding prints. Costs: maker fee on both legs at entry and exit.
    Ignores basis drift between spot and perp (small, mean-reverting, but not zero)."""
    f = funding.sort_index()
    sig = (f.rolling(lookback).mean() > threshold).shift(1, fill_value=False)
    earned = f.where(sig, 0.0)
    switches = sig.astype(int).diff().abs().fillna(0)
    costs = switches * fee_leg * legs * 2 / 2  # each switch = open or close both legs
    pnl = earned - costs
    years = (f.index[-1] - f.index[0]).days / 365.25
    eq = (1 + pnl).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    by_year = pnl.groupby(pnl.index.year).sum() * 100
    return {"apr_%": float((eq.iloc[-1] ** (1 / years) - 1) * 100), "time_in_market_%": float(sig.mean() * 100),
            "switches": int(switches.sum()), "max_dd_%": float(dd * 100),
            "pct_funding_prints_negative_while_in": float((f[sig] < 0).mean() * 100),
            "by_year_%": by_year.round(2).to_dict()}


def trade_stats(t: pd.DataFrame, label: str = "") -> dict:
    if t.empty:
        return {"label": label, "n": 0}
    r = t.ret.to_numpy()
    yrs = max((t.entry_time.iloc[-1] - t.entry_time.iloc[0]).days / 365.25, 0.5)
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    return {"label": label, "n": len(t), "trades_per_year": len(t) / yrs,
            "win_%": 100 * (r > 0).mean(), "avg_trade_%": 100 * r.mean(),
            "avg_R": float(t.r.mean()) if "r" in t else np.nan,
            "profit_factor": gp / gl if gl else np.inf,
            "sum_%": 100 * r.sum(), "worst_trade_%": 100 * r.min()}
