"""ICT / PB Blake entry models as exact, testable rules (no lookahead).

Every model is the same skeleton, which is how ICT himself describes them:

    resting liquidity  ->  sweep inside a time window  ->  trigger  ->  stop / target

Liquidity levels per New York day D (crypto trades 24/7, so midnight-to-midnight NY):
    PDH / PDL     previous NY day high / low
    ASIA H / L    D-1 20:00 -> D 00:00 ET
    LON  H / L    D 02:00 -> 05:00 ET
A level only counts if price has NOT traded through it between its formation and the
window start (i.e. the liquidity is still resting).

Windows (ET):
    london_kz   02:00-05:00   levels: Asia, PDH/PDL           (2022 model, Judas swing)
    ny_kz       07:00-10:00   levels: Asia, London, PDH/PDL   (2022 model)
    ny_am_mech  09:30-11:00   levels: Asia, London, PDH/PDL   (PB Blake Mech model)
    silver_am   10:00-11:00   levels: Asia, London, PDH/PDL, 09:30-10:00 range (Silver Bullet)

Triggers (bearish case shown; bullish is the mirror):
    ifvg  (Mech model)  after buy-side is swept, a BULLISH FVG that formed inside the
          manipulation leg (leg low -> sweep high) is closed through by a body
          (tf close < FVG low).  Market entry at that close.  Must happen within
          `trigger_min` minutes of the first sweep.
    fvg   (2022 model / Silver Bullet)  after the sweep, price closes below the last
          tf swing low formed inside the leg (market structure shift) and the MSS
          leg (sweep high -> MSS bar) holds a BEARISH FVG.  Limit sell at the FVG's
          proximal edge (its low).
    ote   same MSS, limit sell at the 70.5% retracement of sweep high -> MSS low.

Stops: 'sweep' = the sweep extreme (highest high since the sweep, at trigger time);
       'fvg'   = far edge of the iFVG / entry FVG (PB Blake's tighter stop).
Targets: fixed 1R / 2R / 3R, or 'liq' = nearest opposing resting level (needs >= 1R).
All trades flat at 16:00 ET. Same-bar stop+target counts as a stop (conservative).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NY = "America/New_York"

WINDOWS = {
    "london_kz": ((2, 0), (5, 0), ("asia", "pd")),
    "ny_kz": ((7, 0), (10, 0), ("asia", "lon", "pd")),
    "ny_am_mech": ((9, 30), (11, 0), ("asia", "lon", "pd")),
    "silver_am": ((10, 0), (11, 0), ("asia", "lon", "pd", "or")),
}


@dataclass
class Arr:
    t: np.ndarray  # int64 ns, bar open time UTC
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray


def to_arr(df: pd.DataFrame) -> Arr:
    return Arr(df.index.as_unit("ns").asi8, df.open.to_numpy(float), df.high.to_numpy(float),
               df.low.to_numpy(float), df.close.to_numpy(float))


def resample(df1: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 1:
        return df1
    return df1.resample(f"{minutes}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def _ts(day: pd.Timestamp, hm: tuple[int, int], add_days: int = 0) -> int:
    """NY wall-clock time on NY date `day` -> UTC ns."""
    x = pd.Timestamp(day.year, day.month, day.day, hm[0], hm[1], tz=NY) + pd.Timedelta(days=add_days)
    return x.tz_convert("UTC").value


def _hl(a: Arr, t0: int, t1: int):
    i0, i1 = np.searchsorted(a.t, t0), np.searchsorted(a.t, t1)
    if i1 - i0 < 10:
        return None
    return a.h[i0:i1].max(), a.l[i0:i1].min()


def day_levels(m1: Arr, day: pd.Timestamp) -> dict | None:
    lv = {}
    pd_ = _hl(m1, _ts(day, (0, 0), -1), _ts(day, (0, 0)))
    asia = _hl(m1, _ts(day, (20, 0), -1), _ts(day, (0, 0)))
    lon = _hl(m1, _ts(day, (2, 0)), _ts(day, (5, 0)))
    orr = _hl(m1, _ts(day, (9, 30)), _ts(day, (10, 0)))
    if pd_ is None or asia is None:
        return None
    lv["pd"] = (pd_, _ts(day, (0, 0)))
    lv["asia"] = (asia, _ts(day, (0, 0)))
    if lon:
        lv["lon"] = (lon, _ts(day, (5, 0)))
    if orr:
        lv["or"] = (orr, _ts(day, (10, 0)))
    i_mid = np.searchsorted(m1.t, _ts(day, (0, 0)))
    lv["midnight_open"] = m1.o[i_mid] if i_mid < len(m1.t) else np.nan
    return lv


def resting_levels(m1: Arr, lv: dict, names, w0: int):
    """Levels still untouched between their formation end and window start."""
    highs, lows = [], []
    for nm in names:
        if nm not in lv or nm == "midnight_open":
            continue
        (hi, lo), formed = lv[nm]
        if formed > w0:
            continue
        i0, i1 = np.searchsorted(m1.t, formed), np.searchsorted(m1.t, w0)
        seg_h = m1.h[i0:i1].max() if i1 > i0 else -np.inf
        seg_l = m1.l[i0:i1].min() if i1 > i0 else np.inf
        if seg_h <= hi:
            highs.append(hi)
        if seg_l >= lo:
            lows.append(lo)
    return highs, lows


def _fvgs(tf: Arr, j0: int, j1: int, bullish: bool):
    """FVGs completed at tf bars j in [j0, j1). Returns list of (j, lo, hi)."""
    out = []
    for j in range(max(j0, 2), j1):
        if bullish and tf.l[j] > tf.h[j - 2]:
            out.append((j, tf.h[j - 2], tf.l[j]))
        if not bullish and tf.h[j] < tf.l[j - 2]:
            out.append((j, tf.h[j], tf.l[j - 2]))
    return out


def find_setup(m1: Arr, tf: Arr, tf_ns: int, day: pd.Timestamp, window: str, trigger: str,
               trigger_min: int = 30, leg_lookback_min: int = 60, fill_min: int = 60):
    """Return at most one setup dict for this day/window (first valid one)."""
    (h0, h1, names) = WINDOWS[window]
    lv = day_levels(m1, day)
    if lv is None:
        return None
    w0, w1 = _ts(day, h0), _ts(day, h1)
    eod = _ts(day, (16, 0))
    highs, lows = resting_levels(m1, lv, names, w0)
    if not highs and not lows:
        return None
    i0, i1 = np.searchsorted(m1.t, w0), np.searchsorted(m1.t, w1)
    one = 60_000_000_000
    for i in range(i0, i1):
        for side in (-1, 1):  # -1 = buy-side swept -> look for shorts; +1 = sell-side swept -> longs
            lvls = highs if side == -1 else lows
            if not lvls:
                continue
            swept = [x for x in lvls if (m1.h[i] > x if side == -1 else m1.l[i] < x)]
            if not swept:
                continue
            s = _run_after_sweep(m1, tf, tf_ns, i, side, trigger, trigger_min, leg_lookback_min,
                                 fill_min, eod, highs, lows)
            if s is not None:
                s.update(day=day, window=window, trigger=trigger, level=swept[0],
                         midnight_open=lv["midnight_open"])
                return s
            # this side's levels are spent once swept and failed
            if side == -1:
                highs = [x for x in highs if x >= m1.h[i]]
            else:
                lows = [x for x in lows if x <= m1.l[i]]
    return None


def _run_after_sweep(m1, tf, tf_ns, i_sweep, side, trigger, trigger_min, leg_lookback_min,
                     fill_min, eod, highs, lows):
    one = 60_000_000_000
    t_sweep = m1.t[i_sweep]
    # manipulation leg start: extreme opposite to the sweep in the lookback before it
    k0 = max(0, i_sweep - leg_lookback_min)
    if side == -1:
        leg_start_i = k0 + int(np.argmin(m1.l[k0:i_sweep + 1]))
    else:
        leg_start_i = k0 + int(np.argmax(m1.h[k0:i_sweep + 1]))
    t_leg = m1.t[leg_start_i]
    t_end = t_sweep + trigger_min * one
    # tf bars: tf bar j is known at t[j] + tf_ns
    j_leg = np.searchsorted(tf.t, t_leg)
    j_first_close = np.searchsorted(tf.t, t_sweep - tf_ns + one)  # first tf bar closing after sweep minute
    j_last = np.searchsorted(tf.t, t_end - tf_ns, side="right")
    ext = m1.h[i_sweep] if side == -1 else m1.l[i_sweep]
    if trigger == "ifvg":
        # FVGs of the leg's direction (bullish if leg went up into buy-side) formed inside the leg
        cands = _fvgs(tf, j_leg, j_first_close + 1, bullish=(side == -1))
        cands = [f for f in cands if tf.t[f[0]] >= t_leg]
        if not cands:
            return None
        for j in range(j_first_close, j_last):
            close_t = tf.t[j] + tf_ns
            im = np.searchsorted(m1.t, close_t) - 1
            ext = max(ext, m1.h[i_sweep:im + 1].max()) if side == -1 else min(ext, m1.l[i_sweep:im + 1].min())
            # FVGs formed up to now inside the leg (before the trigger bar) also count
            live = cands + [f for f in _fvgs(tf, j_first_close + 1, j, bullish=(side == -1))]
            for (jf, lo, hi) in live:
                if jf >= j:
                    continue
                if (side == -1 and tf.c[j] < lo) or (side == 1 and tf.c[j] > hi):
                    entry = tf.c[j]
                    stop_sweep = ext
                    stop_fvg = hi if side == -1 else lo
                    return dict(side=side, t_entry=close_t, entry=entry, stop_sweep=stop_sweep,
                                stop_fvg=stop_fvg, order="market", eod=eod, highs=highs, lows=lows)
        return None
    # MSS-based triggers ('fvg' / 'ote')
    # swing points on tf inside the leg (pivot 2 left / 2 right, confirmed)
    for j in range(j_first_close, j_last):
        close_t = tf.t[j] + tf_ns
        im = np.searchsorted(m1.t, close_t) - 1
        ext = m1.h[i_sweep:im + 1].max() if side == -1 else m1.l[i_sweep:im + 1].min()
        # last confirmed swing low (for shorts) between leg start and the sweep
        seg = m1.h[i_sweep:im + 1] if side == -1 else m1.l[i_sweep:im + 1]
        i_ext = i_sweep + int(np.argmax(seg) if side == -1 else np.argmin(seg))
        j_ext = np.searchsorted(tf.t, m1.t[i_ext], side="right") - 1
        piv = None
        # the swing that launched the final run into the extreme (ICT: MSS = its break)
        for p in range(min(j - 3, j_ext), max(j_leg, 2) - 1, -1):
            if p + 2 >= j:
                continue
            if side == -1 and tf.l[p] < tf.l[p - 1] and tf.l[p] < tf.l[p - 2] and tf.l[p] < tf.l[p + 1] and tf.l[p] < tf.l[p + 2]:
                piv = tf.l[p]; break
            if side == 1 and tf.h[p] > tf.h[p - 1] and tf.h[p] > tf.h[p - 2] and tf.h[p] > tf.h[p + 1] and tf.h[p] > tf.h[p + 2]:
                piv = tf.h[p]; break
        if piv is None:
            continue
        if not ((side == -1 and tf.c[j] < piv) or (side == 1 and tf.c[j] > piv)):
            continue
        # displacement: FVG in the MSS direction formed after the sweep, up to bar j
        gaps = _fvgs(tf, j_ext, j + 1, bullish=(side == 1))
        if not gaps:
            return None  # MSS without displacement: ICT says no trade
        jf, lo, hi = gaps[-1]
        mss_ext = m1.l[i_sweep:im + 1].min() if side == -1 else m1.h[i_sweep:im + 1].max()
        if trigger == "fvg":
            limit = hi if side == 1 else lo  # proximal edge
            stop_fvg = lo if side == 1 else hi
        else:  # ote 70.5%
            limit = mss_ext + 0.705 * (ext - mss_ext)
            stop_fvg = ext
        # wait for the limit fill
        k1 = min(np.searchsorted(m1.t, close_t + fill_min * one), np.searchsorted(m1.t, eod))
        k = np.searchsorted(m1.t, close_t)
        for q in range(k, k1):
            if side == -1 and m1.h[q] >= limit:
                return dict(side=side, t_entry=m1.t[q], i_fill=q, entry=limit, stop_sweep=ext,
                            stop_fvg=stop_fvg, order="limit", eod=eod, highs=highs, lows=lows)
            if side == 1 and m1.l[q] <= limit:
                return dict(side=side, t_entry=m1.t[q], i_fill=q, entry=limit, stop_sweep=ext,
                            stop_fvg=stop_fvg, order="limit", eod=eod, highs=highs, lows=lows)
        return None
    return None


def simulate(m1: Arr, s: dict, stop_kind: str, target: str, fee_taker: float, fee_maker: float,
             slip: float, min_rr_liq: float = 1.0):
    side, entry = s["side"], s["entry"]
    stop = s["stop_sweep"] if stop_kind == "sweep" else s["stop_fvg"]
    risk = (entry - stop) * side
    if not np.isfinite(risk) or risk <= entry * 1e-5:
        return None
    if target.endswith("R"):
        tp = entry + side * float(target[:-1]) * risk
    else:  # nearest opposing resting level
        opp = [x for x in (s["lows"] if side == -1 else s["highs"])]
        opp = [x for x in opp if (x - entry) * side >= min_rr_liq * risk]
        if not opp:
            return None
        tp = min(opp, key=lambda x: abs(x - entry))
    if s["order"] == "market":
        k = np.searchsorted(m1.t, s["t_entry"])
    else:
        k = s["i_fill"] + 1  # be conservative: no exit on the fill minute
    kend = np.searchsorted(m1.t, s["eod"])
    exit_px, outcome = None, "timeout"
    for q in range(k, kend):
        hit_stop = (m1.l[q] <= stop) if side == 1 else (m1.h[q] >= stop)
        hit_tp = (m1.h[q] >= tp) if side == 1 else (m1.l[q] <= tp)
        if hit_stop:
            exit_px, outcome = stop, "stop"; break
        if hit_tp:
            exit_px, outcome = tp, "target"; break
    if exit_px is None:
        if kend - 1 < k:
            return None
        exit_px = m1.c[kend - 1]
    gross_r = (exit_px - entry) * side / risk
    fee_in = fee_taker + slip if s["order"] == "market" else fee_maker
    fee_out = fee_maker if outcome == "target" else fee_taker + slip
    cost_r = (entry * fee_in + exit_px * fee_out) / risk
    return dict(gross_r=gross_r, r=gross_r - cost_r, cost_r=cost_r, outcome=outcome,
                rr=abs(tp - entry) / risk, risk_pct=100 * risk / entry)


# ---------------------------------------------------------------------------
# v2: the 2022 Mentorship model as ICT states it in the transcripts (Ep 2-6, 10, 24, 25, 41)
# ---------------------------------------------------------------------------
ONE_MIN = 60_000_000_000


def _pivots_n1(h, l, i0, i1):
    """3-candle swing highs/lows (ICT: 'you do not need a Williams fractal'). Index p is
    confirmed at p+1 close."""
    sh = [p for p in range(i0 + 1, i1 - 1) if h[p] > h[p - 1] and h[p] > h[p + 1]]
    sl = [p for p in range(i0 + 1, i1 - 1) if l[p] < l[p - 1] and l[p] < l[p + 1]]
    return sh, sl


def levels_v2(m1: Arr, m15: Arr, day: pd.Timestamp, w0: int):
    """Resting liquidity at window start w0: PDH/PDL, last-3-days H/L, Asia, London,
    and 15m 3-candle swing highs/lows formed since midnight. Only levels not yet traded through."""
    cand_h, cand_l = [], []
    for k in (1, 2, 3):
        x = _hl(m1, _ts(day, (0, 0), -k), _ts(day, (0, 0), -k + 1))
        if x:
            cand_h.append((x[0], _ts(day, (0, 0)))); cand_l.append((x[1], _ts(day, (0, 0))))
    for (a, b) in (((20, 0), (0, 0)), ((2, 0), (5, 0))):
        t0 = _ts(day, a, -1 if a[0] >= 18 else 0); t1 = _ts(day, b)
        if t1 <= w0:
            x = _hl(m1, t0, t1)
            if x:
                cand_h.append((x[0], t1)); cand_l.append((x[1], t1))
    j0, j1 = np.searchsorted(m15.t, _ts(day, (0, 0))), np.searchsorted(m15.t, w0 - 15 * ONE_MIN)
    sh, sl = _pivots_n1(m15.h, m15.l, j0, j1 + 1)
    cand_h += [(m15.h[p], m15.t[p + 1] + 15 * ONE_MIN) for p in sh]
    cand_l += [(m15.l[p], m15.t[p + 1] + 15 * ONE_MIN) for p in sl]
    i_w = np.searchsorted(m1.t, w0)
    highs, lows = [], []
    for v, t in cand_h:
        i = np.searchsorted(m1.t, t)
        if i < i_w and m1.h[i:i_w].max(initial=-np.inf) <= v:
            highs.append(v)
    for v, t in cand_l:
        i = np.searchsorted(m1.t, t)
        if i < i_w and m1.l[i:i_w].min(initial=np.inf) >= v:
            lows.append(v)
    return sorted(set(highs)), sorted(set(lows))


def find_2022_v2(m1: Arr, tfs: dict, day: pd.Timestamp, w=((8, 30), (11, 0)), cancel=(11, 30),
                 premium=True, open_filter=True, cascade=(5, 4, 3, 2, 1), mss_within=60):
    """Return the first setup of the session, or None. tfs: {minutes: Arr} incl. 1 and 15."""
    m15 = tfs[15]
    w0, w1, t_cancel, eod = _ts(day, w[0]), _ts(day, w[1]), _ts(day, cancel), _ts(day, (16, 0))
    highs, lows = levels_v2(m1, m15, day, w0)
    i_mid = np.searchsorted(m1.t, _ts(day, (0, 0)))
    i_830 = np.searchsorted(m1.t, _ts(day, (8, 30)))
    if i_830 >= len(m1.t):
        return None
    mid_open, o830 = m1.o[i_mid], m1.o[i_830]
    i0, i1 = np.searchsorted(m1.t, w0), np.searchsorted(m1.t, w1)
    used = set()
    for i in range(i0, i1):
        for side in (-1, 1):
            lv = highs if side == -1 else lows
            hit = [x for x in lv if x not in used and (m1.h[i] > x if side == -1 else m1.l[i] < x)]
            if not hit:
                continue
            used.update(hit)
            s = _mss_fvg(m1, tfs, i, side, min(i1 + 30, np.searchsorted(m1.t, t_cancel)), mss_within,
                         premium, cascade, t_cancel, eod)
            if s is None:
                continue
            if open_filter:
                ref = min(mid_open, o830) if side == -1 else max(mid_open, o830)
                if (side == -1 and s["entry"] < ref) or (side == 1 and s["entry"] > ref):
                    continue
            s.update(day=day, highs=highs, lows=lows, mid_open=mid_open, o830=o830)
            return s
    return None


def _mss_fvg(m1, tfs, i_sweep, side, i_limit, mss_within, premium, cascade, t_cancel, eod):
    h, l, c = m1.h, m1.l, m1.c
    # nearest short-term low (shorts) = most recent confirmed 3-candle swing low before the sweep bar
    k0 = max(1, i_sweep - 240)
    sh, sl = _pivots_n1(h, l, k0, i_sweep + 1)
    piv_list = sl if side == -1 else sh
    if not piv_list:
        return None
    trig = l[piv_list[-1]] if side == -1 else h[piv_list[-1]]
    i_end = min(i_sweep + mss_within, i_limit)
    for i in range(i_sweep, i_end):
        # the extreme keeps updating until the MSS
        seg = h[i_sweep:i + 1] if side == -1 else l[i_sweep:i + 1]
        i_ext = i_sweep + int(np.argmax(seg) if side == -1 else np.argmin(seg))
        if i > i_ext:
            # new swing low formed after a higher extreme replaces the trigger (nearest ST low)
            sh2, sl2 = _pivots_n1(h, l, max(k0, i_ext - 240), i_ext + 1)
            pl = sl2 if side == -1 else sh2
            if pl:
                trig = l[pl[-1]] if side == -1 else h[pl[-1]]
        if not ((side == -1 and c[i] < trig) or (side == 1 and c[i] > trig)):
            continue
        # displacement leg = extreme -> this close. Cascade 5->1 for the first TF with an FVG inside it
        t_a, t_b = m1.t[i_ext], m1.t[i] + ONE_MIN
        leg_hi, leg_lo = (h[i_ext], l[i_ext:i + 1].min()) if side == -1 else (h[i_ext:i + 1].max(), l[i_ext])
        mid = (leg_hi + leg_lo) / 2
        for tfm in cascade:
            tf = tfs[tfm]
            ja = np.searchsorted(tf.t, t_a)
            jb = np.searchsorted(tf.t, t_b - tfm * ONE_MIN, side="right")  # bars fully closed by t_b
            gaps = [g for g in _fvgs(tf, ja + 2, jb, bullish=(side == 1)) if g[0] - 2 >= ja]
            if not gaps:
                continue
            jf, lo, hi = gaps[0]  # first FVG in the leg (closest to the premium)
            if premium and ((side == -1 and lo < mid) or (side == 1 and hi > mid)):
                gaps = [g for g in gaps if (g[1] >= mid if side == -1 else g[2] <= mid)]
                if not gaps:
                    return None  # FVG only in the discount: not a valid short (Ep 25/29)
                jf, lo, hi = gaps[0]
            entry = lo if side == -1 else hi  # candle 3's high (shorts) / low (longs)
            c2 = jf - 1
            stop_c2 = (tf.h[c2] if side == -1 else tf.l[c2])
            stop_sw = leg_hi if side == -1 else leg_lo
            # wait for the retrace fill; cancel at t_cancel or if price runs 1 leg beyond (chasing)
            q0 = i + 1
            q1 = np.searchsorted(m1.t, t_cancel)
            for q in range(q0, q1):
                if (side == -1 and h[q] >= entry) or (side == 1 and l[q] <= entry):
                    return dict(side=side, t_entry=m1.t[q], i_fill=q, entry=entry, stop_fvg=stop_c2,
                                stop_sweep=stop_sw, leg_hi=leg_hi, leg_lo=leg_lo, tf=tfm,
                                order="limit", eod=eod)
            return None
        return None  # MSS with no FVG on any TF = no trade (Ep 4, 10)
    return None


def simulate_v2(m1: Arr, s: dict, stop_kind: str, target: str, fee_taker: float, fee_maker: float,
                slip: float, mgmt: bool = False):
    """target: '1R','2R','3R', 'liq' (nearest resting opposing level, >=1R), 'leg' (the displacement
    low/high = nearest internal sell/buy-side), 'pts' (Son's model: 5 ES points ~ 0.12% of price)."""
    side, entry = s["side"], s["entry"]
    stop = s["stop_sweep"] if stop_kind == "sweep" else s["stop_fvg"]
    risk = (entry - stop) * side
    if not np.isfinite(risk) or risk <= entry * 1e-5:
        return None
    if target.endswith("R"):
        tp = entry + side * float(target[:-1]) * risk
    elif target == "leg":
        tp = s["leg_lo"] if side == -1 else s["leg_hi"]
    elif target == "pts":
        tp = entry + side * entry * 0.0012
    else:
        opp = [x for x in (s["lows"] if side == -1 else s["highs"]) if (x - entry) * side >= risk]
        if not opp:
            return None
        tp = min(opp, key=lambda x: abs(x - entry))
    if (tp - entry) * side <= 0:
        return None
    k, kend = s["i_fill"] + 1, np.searchsorted(m1.t, s["eod"])
    exit_px, outcome, cur_stop = None, "timeout", stop
    dist = abs(tp - entry)
    for q in range(k, kend):
        if (m1.l[q] <= cur_stop) if side == 1 else (m1.h[q] >= cur_stop):
            exit_px, outcome = cur_stop, "stop"; break
        if (m1.h[q] >= tp) if side == 1 else (m1.l[q] <= tp):
            exit_px, outcome = tp, "target"; break
        if mgmt:  # Ep 41: at 50% of the way cut risk 25%, at 75% to break-even
            fav = ((m1.h[q] - entry) if side == 1 else (entry - m1.l[q])) / dist
            if fav >= 0.75:
                cur_stop = entry if side == 1 else entry
                cur_stop = max(cur_stop, stop) if side == 1 else min(cur_stop, stop)
            elif fav >= 0.5:
                ns = stop + side * 0.25 * risk
                cur_stop = max(cur_stop, ns) if side == 1 else min(cur_stop, ns)
    if exit_px is None:
        if kend - 1 < k:
            return None
        exit_px = m1.c[kend - 1]
    gross_r = (exit_px - entry) * side / risk
    fee_out = fee_maker if outcome == "target" else fee_taker + slip
    cost_r = (entry * fee_maker + exit_px * fee_out) / risk
    return dict(gross_r=gross_r, r=gross_r - cost_r, cost_r=cost_r, outcome=outcome,
                rr=dist / risk, risk_pct=100 * risk / entry)


# ---------------------------------------------------------------------------
# v2: PB Blake "Mech model" as he states it (videos a58MSiN06_s, n8FqECMb-9o, 9O6JU5_xTd8)
# ---------------------------------------------------------------------------
def unmitigated_fvgs(tf: Arr, t_from: int, t_to: int, bullish: bool, tf_min: int):
    """FVGs completed in [t_from, t_to) that no later candle traded into before t_to.
    Returns list of (lo, hi)."""
    j0, j1 = np.searchsorted(tf.t, t_from), np.searchsorted(tf.t, t_to - tf_min * ONE_MIN, side="right")
    out = []
    for (j, lo, hi) in _fvgs(tf, j0 + 2, j1, bullish):
        if j + 1 >= j1:
            out.append((lo, hi)); continue
        if bullish and tf.l[j + 1:j1].min() > hi:
            out.append((lo, hi))
        if not bullish and tf.h[j + 1:j1].max() < lo:
            out.append((lo, hi))
    return out


def find_mech_v2(m1: Arr, tfs: dict, day: pd.Timestamp, w=((9, 30), (11, 0)), use_fvg_levels=True,
                 use_session_levels=True, cascade=(5, 4, 3, 2, 1), leg_lookback=60, after=None):
    """First Mech setup in the window after time `after` (ns) or None.
    Key level (shorts): price trades up into an unmitigated bearish 5m/15m/1h FVG (last 5 days) and/or
    above a resting PDH / Asia high / London high. Then: highest-TF (5->1m) bullish FVG inside the
    manipulation leg is closed through by a body on its own TF -> market short at that close."""
    w0, w1, eod = _ts(day, w[0]), _ts(day, w[1]), _ts(day, (16, 0))
    start = max(w0, after or w0)
    keys = {-1: [], 1: []}  # -1: levels above (for shorts), +1: below (for longs)
    if use_session_levels:
        lv = day_levels(m1, day)
        if lv is None:
            return None
        hs, ls = resting_levels(m1, lv, ("asia", "lon", "pd"), w0)
        keys[-1] += hs; keys[1] += ls
    if use_fvg_levels:
        for tfm in (5, 15, 60):
            tf = tfs[tfm]
            keys[-1] += [lo for lo, hi in unmitigated_fvgs(tf, w0 - 5 * 86400 * 10**9, w0, False, tfm)]
            keys[1] += [hi for lo, hi in unmitigated_fvgs(tf, w0 - 5 * 86400 * 10**9, w0, True, tfm)]
    i0, i1 = np.searchsorted(m1.t, start), np.searchsorted(m1.t, w1)
    o10 = m1.o[np.searchsorted(m1.t, _ts(day, (10, 0)))] if np.searchsorted(m1.t, _ts(day, (10, 0))) < len(m1.t) else np.nan
    for i in range(i0, i1):
        for side in (-1, 1):
            hit = [x for x in keys[side] if (m1.h[i] >= x if side == -1 else m1.l[i] <= x)]
            if not hit:
                continue
            keys[side] = [x for x in keys[side] if x not in hit]
            s = _mech_trigger(m1, tfs, i, side, i1, cascade, leg_lookback)
            if s is not None:
                s.update(day=day, eod=eod, o10=o10, n_keys=len(hit))
                return s
    return None


def _mech_trigger(m1, tfs, i_key, side, i_stop, cascade, leg_lookback):
    k0 = max(0, i_key - leg_lookback)
    i_leg = k0 + int(np.argmin(m1.l[k0:i_key + 1]) if side == -1 else np.argmax(m1.h[k0:i_key + 1]))
    t_leg = m1.t[i_leg]
    leg_start_px = m1.l[i_leg] if side == -1 else m1.h[i_leg]
    for i in range(i_key, i_stop):
        seg = m1.h[i_key:i + 1] if side == -1 else m1.l[i_key:i + 1]
        i_ext = i_key + int(np.argmax(seg) if side == -1 else np.argmin(seg))
        ext = seg.max() if side == -1 else seg.min()
        t_close = m1.t[i] + ONE_MIN
        for tfm in cascade:  # highest TF with an FVG inside the leg (leg start -> extreme)
            tf = tfs[tfm]
            ja = np.searchsorted(tf.t, t_leg)
            jb = np.searchsorted(tf.t, m1.t[i_ext], side="right")  # bars up to the extreme's bar
            gaps = [g for g in _fvgs(tf, ja + 2, jb, bullish=(side == -1)) if g[0] - 2 >= ja]
            if not gaps:
                continue
            # this TF governs. Act only on its bar closes.
            if (t_close - tf.t[0]) % (tfm * ONE_MIN) != 0:
                break
            j = np.searchsorted(tf.t, t_close - tfm * ONE_MIN)
            if j >= len(tf.t) or tf.t[j] + tfm * ONE_MIN != t_close or tf.t[j] < m1.t[i_ext] - (tfm - 1) * ONE_MIN:
                break
            g = max(gaps, key=lambda x: x[1]) if side == -1 else min(gaps, key=lambda x: x[2])
            _, lo, hi = g
            if (side == -1 and tf.c[j] < lo) or (side == 1 and tf.c[j] > hi):
                return dict(side=side, t_entry=t_close, i_fill=i, entry=tf.c[j], stop_sweep=ext,
                            stop_fvg=tf.h[j] if side == -1 else tf.l[j], leg_start=leg_start_px,
                            tf=tfm, order="market", highs=[], lows=[])
            break
    return None


def simulate_mech(m1: Arr, s: dict, stop_kind: str, target: str, fee_taker: float, fee_maker: float,
                  slip: float, be: bool = True, lows=None, highs=None):
    """Market entry. target '1R','2R','3R' or 'liq'. be: stop to entry once the manipulation leg's
    start (its internal low/high) is taken, as PB Blake does."""
    side, entry = s["side"], s["entry"]
    stop = s["stop_sweep"] if stop_kind == "sweep" else s["stop_fvg"]
    risk = (entry - stop) * side
    if not np.isfinite(risk) or risk <= entry * 1e-5:
        return None
    if target.endswith("R"):
        tp = entry + side * float(target[:-1]) * risk
    else:
        opp = [x for x in ((lows or []) if side == -1 else (highs or [])) if (x - entry) * side >= risk]
        if not opp:
            return None
        tp = min(opp, key=lambda x: abs(x - entry))
    k, kend = s["i_fill"] + 1, np.searchsorted(m1.t, s["eod"])
    cur, exit_px, outcome = stop, None, "timeout"
    for q in range(k, kend):
        if (m1.l[q] <= cur) if side == 1 else (m1.h[q] >= cur):
            exit_px, outcome = cur, ("be" if cur == entry else "stop"); break
        if (m1.h[q] >= tp) if side == 1 else (m1.l[q] <= tp):
            exit_px, outcome = tp, "target"; break
        if be and ((side == -1 and m1.l[q] < s["leg_start"]) or (side == 1 and m1.h[q] > s["leg_start"])) \
                and (s["leg_start"] - entry) * side > 0:
            cur = entry
    if exit_px is None:
        if kend - 1 < k:
            return None
        exit_px = m1.c[kend - 1]
    gross_r = (exit_px - entry) * side / risk
    fee_in = fee_taker + slip
    fee_out = fee_maker if outcome == "target" else fee_taker + slip
    cost_r = (entry * fee_in + exit_px * fee_out) / risk
    return dict(gross_r=gross_r, r=gross_r - cost_r, cost_r=cost_r, outcome=outcome,
                rr=abs(tp - entry) / risk, risk_pct=100 * risk / entry)
