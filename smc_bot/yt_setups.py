"""Three setups learned from YouTube and GitHub and re-tested here (22 Dec 2026). Found by research/youtube, see REPORT_YOUTUBE.md.

rr_yt_zone : fresh 15m supply/demand zone, with the 4h trend (TradingLab, "The Only Trading Strategy You'll Ever Need").
             A 15m close breaks the last swing high. The zone is the candle where that push started. Limit order at the
             zone's near edge, stop just past its far edge, only if the push is already >= 2.5R away from the entry.
rr_yt_st   : 4h Supertrend(8, 4) flip on the right side of the 200 EMA, stop 1.5 ATR (Quant Tactics, "I Tested
             Supertrend + EMA200 for 6 Years"). The video rides the trend; here the target is a fixed 1:2 to 1:3.
rr_yt_vol  : a 3h candle closes more than 2 ATR away from the last close; go with it, stop 2 ATR (the idea behind Freqtrade's
             VolatilitySystem example, written from its rules, no code copied).

Plain Python on closed candles only, so it gives the same signals as the numba research code (tests/test_yt_setups.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K, LOOK, MIN_R, BUF, LIFE = 3, 40, 2.5, 0.05, 100   # swing size, bars searched for the origin, min R to the push, stop buffer (ATR), order life (bars)


def _atr(d: pd.DataFrame, n: int) -> np.ndarray:
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()  # Wilder, as in TradingView


def zones(d: pd.DataFrame) -> list[tuple]:
    """(bar, direction, entry, stop) for every zone order that a closed candle creates."""
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    a, out, trend = _atr(d, 14), [], 0
    top = bot = np.nan         # swing that ends the current trend when broken
    sh = sl = np.nan           # latest unbroken swing high / low
    for i in range(K + 60, len(c)):
        j = i - K              # a swing is known only K bars later
        if h[j] > max(h[j - K:j].max(), h[j + 1:i + 1].max()):
            sh = h[j]
        if l[j] < min(l[j - K:j].min(), l[j + 1:i + 1].min()):
            sl = l[j]
        new = 0
        if trend >= 0 and c[i] > sh and sl == sl:
            trend = new = 1
            bot, sh = sl, np.nan
        elif trend <= 0 and c[i] < sl and sh == sh:
            trend = new = -1
            top, sl = sh, np.nan
        elif trend == 1 and c[i] < bot:
            trend = new = -1
            top = h[i - 20:i + 1].max()
        elif trend == -1 and c[i] > top:
            trend = new = 1
            bot = l[i - 20:i + 1].min()
        if not new or np.isnan(a[i]):
            continue
        w = i - LOOK + int(np.argmin(l[i - LOOK:i + 1]) if new == 1 else np.argmax(h[i - LOOK:i + 1]))
        z = w
        while z > w - 6 and (c[z] - o[z]) * new > 0:  # last opposite candle before the push
            z -= 1
        entry, far = (h[z], l[z]) if new == 1 else (l[z], h[z])
        stop = far - new * BUF * a[i]
        push = h[w:i + 1].max() if new == 1 else l[w:i + 1].min()
        risk = (entry - stop) * new
        if risk > 0 and (push - entry) * new / risk >= MIN_R and (c[i] - entry) * new > 0:
            out.append((i, new, float(entry), float(stop)))
    return out


def supertrend(d: pd.DataFrame, n: int = 8, m: float = 4.0) -> np.ndarray:
    h, l, c, a = d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy(), _atr(d, n)
    s, up, dn, cur = np.zeros(len(c)), np.nan, np.nan, 1
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        mid = (h[i] + l[i]) / 2
        u, w = mid + m * a[i], mid - m * a[i]
        if np.isnan(up):
            up, dn = u, w
        else:
            up = u if u < up or c[i - 1] > up else up
            dn = w if w > dn or c[i - 1] < dn else dn
        cur = -1 if cur == 1 and c[i] < dn else 1 if cur == -1 and c[i] > up else cur
        s[i] = cur
    return s


def find_zone(sym: str, m15: pd.DataFrame, state: pd.Series, now: pd.Timestamp) -> list:
    """Zone orders still waiting to be filled. One already touched is gone: the order would have filled without you."""
    from .rr_setups import Signal
    out, step = [], pd.Timedelta("15min")
    for i, d, entry, stop in zones(m15):
        t = m15.index[i] + step
        k = state.index.searchsorted(t, side="right") - 1
        if t + LIFE * step <= now or k < 0 or int(state.iloc[k]) != d:
            continue
        after = m15.iloc[i + 1:]
        if len(after) and ((after.low.min() <= entry) if d == 1 else (after.high.max() >= entry)):
            continue
        side = "above the last swing high" if d == 1 else "below the last swing low"
        out.append(Signal("rr_yt_zone", sym, d, entry, stop, t, m15.index[i], [
            (True, f"15m candle CLOSED {side}"), (True, f"fresh {'demand' if d == 1 else 'supply'} zone, not touched since"),
            (True, f"the push already went {MIN_R}R or more past the entry"), (True, f"4h trend is {'up' if d == 1 else 'down'}: trading with it")],
            limit=True, fill_by=t + LIFE * step))
    return out


def find_supertrend(sym: str, h4: pd.DataFrame, now: pd.Timestamp) -> list:
    from .rr_setups import Signal
    s, a = supertrend(h4), _atr(h4, 14)
    e = h4.close.ewm(span=200, adjust=False, min_periods=200).mean().to_numpy()
    out = []
    for i in range(max(1, len(h4) - 7), len(h4)):
        c, d = float(h4.close.iloc[i]), int(s[i])
        if s[i - 1] and d != s[i - 1] and (c - e[i]) * d > 0:
            out.append(Signal("rr_yt_st", sym, d, c, c - d * 1.5 * float(a[i]), h4.index[i] + pd.Timedelta("4h"), h4.index[i], [
                (True, f"4h Supertrend flipped {'up' if d == 1 else 'down'}"), (True, f"price is {'above' if d == 1 else 'below'} the 4h 200 EMA")]))
    return out


def find_volatility(sym: str, h3: pd.DataFrame, now: pd.Timestamp) -> list:
    from .rr_setups import Signal
    c, a = h3.close.to_numpy(), 2 * _atr(h3, 14)
    out = []
    for i in range(max(1, len(h3) - 9), len(h3)):
        move = c[i] - c[i - 1]
        if abs(move) > a[i - 1]:
            d = 1 if move > 0 else -1
            out.append(Signal("rr_yt_vol", sym, d, float(c[i]), float(c[i] - d * a[i]), h3.index[i] + pd.Timedelta("3h"), h3.index[i], [
                (True, f"3h candle closed {abs(move) / a[i - 1] * 2:.1f} ATR {'higher' if d == 1 else 'lower'} than the one before (needs 2)"),
                (True, "stop 2 ATR away, outside normal noise")]))
    return out
