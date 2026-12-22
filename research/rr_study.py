"""Which setups hold up with a fixed 1:2 / 1:2.5 / 1:3 target? (22 Dec 2026)

  python research/rr_study.py DATA_DIR OUT_DIR      DATA_DIR holds {BTC,ETH,SOL,BNB,XRP}.parquet, 1m UTC candles

Every exit is checked on 1-minute candles. Stop first if stop and target share a minute. Limit orders need a trade
THROUGH the level, and the fill minute can stop the trade out but never pay the target. One open trade per coin and
setup. Judged on gross R; the fee (0.05% taker + 0.02% slippage a side, 0.02% on target limits) is reported next to it.
2020-23 picks, 2024-26 checks. CIs resample whole weeks across all coins, because the coins move together.
"""
from __future__ import annotations

import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smc_bot import ltf_rules as R, smc, strategy as S  # noqa: E402
from smc_bot.data import resample  # noqa: E402
from smc_bot.forward_ltf import sweep_signals  # noqa: E402

warnings.filterwarnings("ignore")
COINS = ["BTC", "ETH", "SOL", "BNB", "XRP"]
RRS = (2.0, 2.5, 3.0)
TAKER, MAKER, SLIP = 0.0005, 0.0002, 0.0002
SPLIT = pd.Timestamp("2024-01-01", tz="UTC")


@njit(cache=True)
def walk(o, h, l, c, i0, d, entry, stop, rr, hold, limit, wait):
    """-> (fill index, exit index, gross R, kind) kind 0 stop, 1 target, 2 time, -1 never filled / invalid."""
    n = len(c)
    f = i0
    if limit:
        f = -1
        for k in range(i0, min(i0 + wait, n)):
            if (d == 1 and l[k] < entry) or (d == -1 and h[k] > entry):
                f = k
                break
        if f < 0:
            return -1, -1, 0.0, -1
    elif i0 < n:
        entry = o[i0]
    risk = (entry - stop) * d
    if risk <= 0 or f >= n:
        return -1, -1, 0.0, -1
    tgt = entry + d * rr * risk
    end = min(f + hold, n)
    for k in range(f, end):
        if (d == 1 and l[k] <= stop) or (d == -1 and h[k] >= stop):
            px = stop
            if k > f and ((d == 1 and o[k] < stop) or (d == -1 and o[k] > stop)):
                px = o[k]
            return f, k, (px - entry) * d / risk, 0
        if limit and k == f:
            continue
        if (d == 1 and h[k] >= tgt) or (d == -1 and l[k] <= tgt):
            return f, k, rr, 1
    return f, end - 1, (c[end - 1] - entry) * d / risk, 2


def trend_state(d: pd.DataFrame, bear: pd.Series, n4=120, k4=3.0) -> pd.Series:
    """Same rules as smc_bot.forward_ltf.trend_state, on a price frame. Indexed by 4h close time."""
    c, a = d.close.values, smc.atr(d, 20).values
    hh, ll = d.high.rolling(n4).max().shift(1).values, d.low.rolling(n4).min().shift(1).values
    closes = d.index + pd.Timedelta("4h")
    bv = bear.reindex(closes, method="ffill").fillna(False).astype(bool).values
    st, pos, stop, ext = np.zeros(len(d)), 0, 0.0, 0.0
    for i in range(len(d)):
        if pos:
            ext = max(ext, c[i]) if pos == 1 else min(ext, c[i])
            stop = max(stop, ext - k4 * a[i]) if pos == 1 else min(stop, ext + k4 * a[i])
            if (c[i] - stop) * pos < 0:
                pos = 0
        if not pos and np.isfinite(hh[i]) and np.isfinite(a[i]):
            if c[i] > hh[i]:
                pos, ext, stop = 1, c[i], c[i] - k4 * a[i]
            elif c[i] < ll[i] and bv[i]:
                pos, ext, stop = -1, c[i], c[i] + k4 * a[i]
        st[i] = pos
    return pd.Series(st, closes)


def signals(coin: str, m1: pd.DataFrame, bear: pd.Series) -> pd.DataFrame:
    """rows: setup, t (order time), d, entry (limit only), stop, limit, wait, hold (minutes)"""
    rows = []

    def add(name, t, d, stop, hold, entry=np.nan, wait=0):
        rows.append((name, t, int(d), float(entry), float(stop), wait > 0, int(wait), int(hold)))

    fr = {tf: resample(m1, tf) for tf in ("5min", "15min", "1h", "4h", "1D")}
    # A. breakouts
    for tf, n, lab, hold in (("4h", 120, "4h 120-bar breakout", 60 * 24 * 40), ("1D", 20, "Daily 20-day breakout", 60 * 24 * 90)):
        d = fr[tf]
        a = smc.atr(d, 20).values
        hh, ll = d.high.rolling(n).max().shift(1).values, d.low.rolling(n).min().shift(1).values
        t = d.index + pd.Timedelta({"4h": "4h", "1D": "1D"}[tf])
        bv = bear.reindex(t, method="ffill").fillna(False).astype(bool).values
        c = d.close.values
        for i in range(n + 20, len(d)):
            for k in (1.5, 2.0, 3.0):
                if c[i] > hh[i]:
                    add(f"{lab} LONG, {k:g} ATR stop", t[i], 1, c[i] - k * a[i], hold)
                elif c[i] < ll[i] and bv[i]:
                    add(f"{lab} SHORT (bear), {k:g} ATR stop", t[i], -1, c[i] + k * a[i], hold)
    # B. sweep -> CHoCH on three timeframes
    for tf, hold in (("15min", 60 * 24 * 3), ("1h", 60 * 24 * 10), ("4h", 60 * 24 * 30)):
        d = fr[tf]
        for j, dr, ext in sweep_signals(d):
            stop = ext * (1 - 0.0005 * dr)
            if (d.close.iat[j] - stop) * dr / d.close.iat[j] >= 0.0015:
                add(f"{tf} sweep->CHoCH", d.index[j] + pd.Timedelta(tf), dr, stop, hold)
    # C. the user's rule sheet (M5), full size to a fixed target
    p5 = R.prepare(fr["5min"])
    tr = R.run(fr["5min"], p5, R.LtfParams(hold_bars=1))
    for s in tr.itertuples():
        add("Rule sheet (4H bias, M15 sweep, M5 CHoCH retest)", s.entry_time, s.direction, s.stop, 60 * 24, s.entry, 30)
    # D. CRT, every entry version
    for tf, hold in (("4h", 60 * 24 * 3), ("1D", 60 * 24 * 10)):
        for em in ("close", "ltf_choch", "fvg_retrace"):
            su = S.build_setups(fr["1h"], S.Config(setup_tf=tf, entry_model=em, min_rr=0.0))
            for s in su.itertuples():
                nm = f"{'H4' if tf == '4h' else 'D1'} CRT, {em}"
                lim = dict(entry=s.entry, wait=120) if s.limit_fill else {}
                add(nm, s.entry_time, s.direction, s.stop, hold, **lim)
                if s.swept_key_level:
                    add(nm + " + swept prior " + ("day" if tf == "4h" else "week"), s.entry_time, s.direction, s.stop, hold, **lim)
    # E. 1H CRT + 15m FVG, the old m15 leg, with its 1.5x stop
    su = S.build_setups(fr["15min"], S.Config(base_tf="15min", bias_tf="4h", setup_tf="1h", entry_model="fvg_retrace",
                                              fvg_wait_bars=8, max_hold_setup_candles=3))
    for s in su[su.bias_aligned & su.killzone].itertuples():
        add("m15 leg: 1H CRT + 15m FVG", s.entry_time, s.direction, s.entry - 1.5 * (s.entry - s.stop), 60 * 24, s.entry, 60)
    out = pd.DataFrame(rows, columns=["setup", "t", "d", "entry", "stop", "limit", "wait", "hold"])
    st = trend_state(fr["4h"], bear)
    k = st.index.searchsorted(pd.DatetimeIndex(out.t), side="right") - 1
    out["state"] = np.where(k >= 0, st.values[np.maximum(k, 0)], 0)
    aligned = out[~out.setup.str.contains("breakout") & (out.state == out.d)].copy()
    aligned["setup"] += " | with 4h trend"
    out = pd.concat([out, aligned])
    out["coin"] = coin
    return out.sort_values(["setup", "t"])


def trades(sig: pd.DataFrame, m1: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
    pos = m1.index.searchsorted(pd.DatetimeIndex(sig.t))
    out = []
    for rr in RRS:
        busy, last = -1, None
        for i, s in zip(pos, sig.itertuples()):
            if s.setup != last:
                busy, last = -1, s.setup
            if i <= busy or i >= len(o):
                continue
            f, x, g, kind = walk(o, h, l, c, i, s.d, s.entry, s.stop, rr, s.hold, s.limit, s.wait)
            if kind < 0:
                continue
            busy = x
            e = s.entry if s.limit else o[f]
            fee = ((MAKER if s.limit else TAKER + SLIP) + (MAKER if kind == 1 else TAKER + SLIP)) * e / abs(e - s.stop)
            out.append((s.setup, s.coin, rr, m1.index[f], m1.index[x], s.d, abs(e - s.stop) / e * 100, g, fee, kind))
    return pd.DataFrame(out, columns=["setup", "coin", "rr", "t", "t_exit", "d", "stop_pct", "gross", "fee", "kind"])


def ci(t: pd.Series, r: np.ndarray, reps=3000, seed=1):
    g = pd.DataFrame({"w": t.dt.tz_localize(None).dt.to_period("W").astype(str).values, "r": r}).groupby("w").r.agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    ix = np.random.default_rng(seed).integers(0, len(g), (reps, len(g)))
    m = s[ix].sum(1) / n[ix].sum(1)
    return np.percentile(m, [2.5, 97.5])


def table(tr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (setup, rr), g in tr.groupby(["setup", "rr"]):
        row = dict(setup=setup, rr=rr)
        for lab, s in (("pick", g[g.t < SPLIT]), ("check", g[g.t >= SPLIT]), ("all", g)):
            lo, hi = ci(s.t, s.gross.values) if len(s) > 9 else (np.nan, np.nan)
            row |= {f"n_{lab}": len(s), f"win_{lab}": 100 * (s.gross > 0).mean(), f"gross_{lab}": s.gross.mean(), f"lo_{lab}": lo, f"hi_{lab}": hi}
        row |= dict(fee=g.fee.mean(), net=(g.gross - g.fee).mean(), stop_pct=g.stop_pct.median(),
                    hold_h=((g.t_exit - g.t).dt.total_seconds() / 3600).median(), coins_pos=int((g.groupby("coin").gross.mean() > 0).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def one(a):
    coin, src, bear = a
    m1 = pd.read_parquet(f"{src}/{coin}.parquet")
    sig = signals(coin, m1, bear)
    return sig, trades(sig, m1)


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = resample(pd.read_parquet(f"{src}/BTC.parquet"), "1D").close
    bear = d < d.rolling(200).mean()
    bear.index = bear.index + pd.Timedelta("1D")  # known once the day has closed
    with Pool(4) as p:
        res = p.map(one, [(c, src, bear) for c in COINS], chunksize=1)
    tr = pd.concat([r[1] for r in res], ignore_index=True)
    pd.concat([r[0] for r in res], ignore_index=True).to_parquet(out / "signals.parquet")
    tr.to_parquet(out / "trades.parquet")
    table(tr).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
