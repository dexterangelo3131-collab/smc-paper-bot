"""Smart Money Concepts primitives, implemented CAUSALLY (no lookahead).

Why not just use the `smartmoneyconcepts` package directly? Its swing detector is a centered
window: a swing at bar i is only knowable at bar i+n, but the package stamps it at bar i. Feeding
that into a backtest silently leaks the future and inflates win rates. Here every event carries
the bar index at which it became KNOWABLE (`confirmed_at`), and downstream code only uses it from
then on. tests/test_no_lookahead.py checks that truncating the data never changes past outputs.

Definitions (stated, because SMC is taught inconsistently):
- Swing high at i: high[i] is the strict max of high[i-n .. i+n]. Confirmed at bar i+n.
- BOS/CHoCH: a CLOSE beyond the most recent confirmed swing. Same direction as current
  structure -> BOS, opposite -> CHoCH (change of character).
- Order block: for a bullish break, the last down-close candle between the swing low that
  preceded the break and the break bar (mirror for bearish). Zone = that candle's high..low.
- FVG: 3-candle imbalance. Bullish if low[i] > high[i-2]; known at close of i.
- Liquidity sweep: wick through a confirmed swing level, close back on the original side.
- Premium/discount: position of price inside the current dealing range (last confirmed swing
  low .. swing high); <0.5 discount, >0.5 premium.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Swing:
    idx: int            # bar of the extreme
    confirmed_at: int   # first bar at which it is knowable
    price: float
    kind: str           # 'high' | 'low'


def swings(df: pd.DataFrame, n: int = 3) -> list[Swing]:
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    out: list[Swing] = []
    for i in range(n, len(df) - n):
        wh = h[i - n:i + n + 1]
        if h[i] == wh.max() and (wh == h[i]).sum() == 1:
            out.append(Swing(i, i + n, h[i], "high"))
        wl = l[i - n:i + n + 1]
        if l[i] == wl.min() and (wl == l[i]).sum() == 1:
            out.append(Swing(i, i + n, l[i], "low"))
    out.sort(key=lambda s: (s.confirmed_at, s.idx))
    return out


@dataclass
class StructureEvent:
    idx: int          # bar whose close broke structure
    kind: str         # 'BOS' | 'CHoCH'
    direction: int    # +1 bullish, -1 bearish
    level: float      # broken swing price
    swing_idx: int
    ob: tuple | None = None   # (top, bottom, bar_idx) of the order block


@dataclass
class StructureState:
    """Per-bar causal state arrays."""
    trend: np.ndarray            # +1 / -1 / 0 at each bar (after that bar's close)
    last_high: np.ndarray        # last confirmed swing high price known at bar
    last_low: np.ndarray
    events: list[StructureEvent] = field(default_factory=list)


def structure(df: pd.DataFrame, n: int = 3) -> StructureState:
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    N = len(df)
    sw = swings(df, n)
    trend = np.zeros(N, dtype=int)
    lh = np.full(N, np.nan)
    ll = np.full(N, np.nan)
    events: list[StructureEvent] = []
    k = 0
    cur_hi: Swing | None = None
    cur_lo: Swing | None = None
    hi_broken = lo_broken = True
    t = 0
    for i in range(N):
        while k < len(sw) and sw[k].confirmed_at <= i:
            s = sw[k]
            if s.kind == "high":
                cur_hi, hi_broken = s, False
            else:
                cur_lo, lo_broken = s, False
            k += 1
        if cur_hi is not None and not hi_broken and c[i] > cur_hi.price:
            kind = "BOS" if t == 1 else "CHoCH"
            start = cur_lo.idx if cur_lo is not None and cur_lo.idx < i else max(0, i - 20)
            ob = None
            for j in range(i - 1, start - 1, -1):
                if c[j] < o[j]:
                    ob = (h[j], l[j], j)
                    break
            events.append(StructureEvent(i, kind, 1, cur_hi.price, cur_hi.idx, ob))
            hi_broken, t = True, 1
        elif cur_lo is not None and not lo_broken and c[i] < cur_lo.price:
            kind = "BOS" if t == -1 else "CHoCH"
            start = cur_hi.idx if cur_hi is not None and cur_hi.idx < i else max(0, i - 20)
            ob = None
            for j in range(i - 1, start - 1, -1):
                if c[j] > o[j]:
                    ob = (h[j], l[j], j)
                    break
            events.append(StructureEvent(i, kind, -1, cur_lo.price, cur_lo.idx, ob))
            lo_broken, t = True, -1
        trend[i] = t
        lh[i] = cur_hi.price if cur_hi is not None else np.nan
        ll[i] = cur_lo.price if cur_lo is not None else np.nan
    return StructureState(trend, lh, ll, events)


@dataclass
class FVG:
    idx: int          # bar at whose close the gap exists
    direction: int
    top: float
    bottom: float
    filled_at: int | None = None


def fvgs(df: pd.DataFrame, min_size_frac: float = 0.0) -> list[FVG]:
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    out: list[FVG] = []
    for i in range(2, len(df)):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) / c[i] >= min_size_frac:
            out.append(FVG(i, 1, l[i], h[i - 2]))
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) / c[i] >= min_size_frac:
            out.append(FVG(i, -1, l[i - 2], h[i]))
    # fill tracking (causal: filled_at > idx)
    for g in out:
        if g.direction == 1:
            hit = np.nonzero(l[g.idx + 1:] <= g.bottom)[0]
        else:
            hit = np.nonzero(h[g.idx + 1:] >= g.top)[0]
        g.filled_at = int(g.idx + 1 + hit[0]) if len(hit) else None
    return out


def sweeps(df: pd.DataFrame, n: int = 3, lookback: int = 50) -> pd.DataFrame:
    """Bars that wick through a confirmed, still-untaken swing and close back inside.

    Returns a frame indexed like df with columns sweep_dir (+1 = swept lows -> bullish,
    -1 = swept highs -> bearish, 0 none) and swept_level.
    """
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    sw = swings(df, n)
    N = len(df)
    sdir = np.zeros(N, dtype=int)
    lvl = np.full(N, np.nan)
    active_hi: list[Swing] = []
    active_lo: list[Swing] = []
    k = 0
    for i in range(N):
        while k < len(sw) and sw[k].confirmed_at <= i:
            (active_hi if sw[k].kind == "high" else active_lo).append(sw[k])
            k += 1
        active_hi = [s for s in active_hi if i - s.idx <= lookback]
        active_lo = [s for s in active_lo if i - s.idx <= lookback]
        taken_hi = [s for s in active_hi if h[i] > s.price]
        taken_lo = [s for s in active_lo if l[i] < s.price]
        if taken_hi and c[i] < min(s.price for s in taken_hi):
            sdir[i], lvl[i] = -1, max(s.price for s in taken_hi)
        elif taken_lo and c[i] > max(s.price for s in taken_lo):
            sdir[i], lvl[i] = 1, min(s.price for s in taken_lo)
        # once traded through, liquidity is gone
        active_hi = [s for s in active_hi if h[i] <= s.price]
        active_lo = [s for s in active_lo if l[i] >= s.price]
    return pd.DataFrame({"sweep_dir": sdir, "swept_level": lvl}, index=df.index)


def premium_discount(price: float, range_low: float, range_high: float) -> float:
    """0 = range low, 1 = range high. NaN if no valid range."""
    if not np.isfinite(range_low) or not np.isfinite(range_high) or range_high <= range_low:
        return float("nan")
    return (price - range_low) / (range_high - range_low)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


# ----------------------------------------------------------------- zones with a lifecycle
@dataclass
class Zone:
    kind: str            # 'OB' | 'breaker' | 'FVG' | 'IFVG'
    direction: int       # +1 support (bullish) / -1 resistance (bearish)
    top: float
    bottom: float
    active_from: int     # first bar where it is known
    dead_at: int | None  # bar where it was invalidated (close through it)


def order_and_breaker_blocks(df: pd.DataFrame, st: StructureState) -> list[Zone]:
    """Order blocks from structure breaks. An OB that is closed through flips into a breaker:
    a failed bullish OB becomes bearish resistance (and vice versa)."""
    c = df["close"].to_numpy()
    zones: list[Zone] = []
    for e in st.events:
        if e.ob is None:
            continue
        top, bot, _ = e.ob
        ob = Zone("OB", e.direction, top, bot, e.idx + 1, None)
        after = c[e.idx + 1:]
        brk = np.nonzero(after < bot)[0] if e.direction == 1 else np.nonzero(after > top)[0]
        if len(brk):
            j = e.idx + 1 + int(brk[0])
            ob.dead_at = j
            br = Zone("breaker", -e.direction, top, bot, j + 1, None)
            after2 = c[j + 1:]
            brk2 = np.nonzero(after2 > top)[0] if br.direction == -1 else np.nonzero(after2 < bot)[0]
            br.dead_at = j + 1 + int(brk2[0]) if len(brk2) else None
            zones.append(br)
        zones.append(ob)
    return zones


def fvg_and_ifvg(df: pd.DataFrame) -> list[Zone]:
    """FVGs, and inverse FVGs: an FVG that price CLOSES through flips polarity (IFVG)."""
    c = df["close"].to_numpy()
    zones: list[Zone] = []
    for g in fvgs(df):
        z = Zone("FVG", g.direction, g.top, g.bottom, g.idx + 1, None)
        after = c[g.idx + 1:]
        inv = np.nonzero(after < g.bottom)[0] if g.direction == 1 else np.nonzero(after > g.top)[0]
        if len(inv):
            j = g.idx + 1 + int(inv[0])
            z.dead_at = j
            iz = Zone("IFVG", -g.direction, g.top, g.bottom, j, None)  # known at close of j
            after2 = c[j + 1:]
            k2 = np.nonzero(after2 > g.top)[0] if iz.direction == -1 else np.nonzero(after2 < g.bottom)[0]
            iz.dead_at = j + 1 + int(k2[0]) if len(k2) else None
            iz.active_from = j
            zones.append(iz)
        zones.append(z)
    return zones


def zones_alive_at(zones: list[Zone], i: int, kind: str | None = None, direction: int | None = None):
    return [z for z in zones if z.active_from <= i and (z.dead_at is None or z.dead_at > i)
            and (kind is None or z.kind == kind) and (direction is None or z.direction == direction)]


def trendlines(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """Causal trendlines through the last two confirmed swing lows (support, if rising) and swing
    highs (resistance, if falling). Values are projected to every bar. NaN when no valid line."""
    sw = swings(df, n)
    N = len(df)
    sup = np.full(N, np.nan)
    res = np.full(N, np.nan)
    lows, highs = [], []
    k = 0
    for i in range(N):
        while k < len(sw) and sw[k].confirmed_at <= i:
            (lows if sw[k].kind == "low" else highs).append(sw[k])
            k += 1
        if len(lows) >= 2 and lows[-1].price > lows[-2].price:
            a, b = lows[-2], lows[-1]
            sup[i] = b.price + (b.price - a.price) / (b.idx - a.idx) * (i - b.idx)
        if len(highs) >= 2 and highs[-1].price < highs[-2].price:
            a, b = highs[-2], highs[-1]
            res[i] = b.price + (b.price - a.price) / (b.idx - a.idx) * (i - b.idx)
    return pd.DataFrame({"support": sup, "resistance": res}, index=df.index)
