"""The live setups on the two coins Exness lists, with BingX and Exness costs side by side (23 Dec 2026).

  YT_LAB=DIR python research/youtube/dl.py BTCUSDT   (and ETHUSDT)     downloads 1m candles to DIR/raw
  YT_LAB=DIR python research/exness_study.py OUT.csv

Same rules, exits and trade engine as rr_study.py and youtube/study.py. Only the coins and the costs change.
"""
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "youtube"), str(HERE.parent)]
warnings.filterwarnings("ignore")
import rr_study as q  # noqa: E402
import strats as s  # noqa: E402
from smc_bot import broker as B, strategy as S  # noqa: E402
from smc_bot.data import resample  # noqa: E402

CRT = [("1D", "close", "rr_crt_d1", 10), ("4h", "ltf_choch", "rr_crt_h4_choch", 3), ("4h", "fvg_retrace", "rr_crt_h4_fvg", 3)]
SWAP_LONG, SWAP_SHORT = 0.00032, 0.00026  # per day, if the account is NOT swap-free (BTC, $15 and $12 a lot, March 2026)


def candles(coin):
    a = s.load(coin + "USDT")
    ix = pd.to_datetime(a[:, 0].astype("int64"), unit="ms", utc=True)
    return pd.DataFrame(a[:, 1:6], columns=["open", "high", "low", "close", "volume"], index=ix)


def youtube(coin, state):
    a = s.load(coin + "USDT")
    t, o, h, l, c = [np.ascontiguousarray(a[:, i]) for i in range(5)]
    ct = state.index.as_unit("ms").asi8
    zone = s.sd_tradinglab(s.bars(a, 15 * s.M))
    k = np.searchsorted(ct, zone[:, 0], side="right") - 1
    zone = zone[np.where(k >= 0, state.values[np.maximum(k, 0)], 0) == zone[:, 1]]
    out = []
    for name, sig, hold in (("rr_yt_st", s.st_ema200(s.bars(a, 4 * s.H)), 2000 * s.H), ("rr_yt_zone", zone, 500 * 15 * s.M)):
        for rr in (2.0, 3.0):
            d = pd.DataFrame(s.sim(t, o, h, l, c, sig, rr, hold), columns=["t", "d", "gross", "risk", "E", "tx"])
            out.append(d.assign(setup=name, rr=rr, stop_pct=d.risk * 100, days=(d.tx - d.t) / s.D, t=pd.to_datetime(d.t, unit="ms", utc=True)))
    return pd.concat(out)


def classic(coin, what, m, state):
    rows = []

    def add(name, t, d, stop, days, entry=np.nan, wait=0):
        rows.append((name, t, int(d), float(entry), float(stop), wait > 0, wait, days * 1440))

    if what == "breakouts":
        for tf, n, name, days in (("4h", 120, "rr_break_4h", 40), ("1D", 20, "rr_break_1d", 90)):
            d = resample(m, tf)
            a, hh = q.smc.atr(d, 20), d.high.rolling(n).max().shift(1)
            for i in range(n + 20, len(d)):
                if d.close.iat[i] > hh.iat[i]:
                    add(name, d.index[i] + pd.Timedelta(tf), 1, d.close.iat[i] - 3 * a.iat[i], days)
    else:
        tf, em, name, days = what
        for x in S.build_setups(resample(m, "1h"), S.Config(setup_tf=tf, entry_model=em, min_rr=0.0)).itertuples():
            i = state.index.searchsorted(x.entry_time, side="right") - 1
            if i >= 0 and state.iat[i] == x.direction:
                add(name, x.entry_time, x.direction, x.stop, days, **(dict(entry=x.entry, wait=120) if x.limit_fill else {}))
    sig = pd.DataFrame(rows, columns=["setup", "t", "d", "entry", "stop", "limit", "wait", "hold"]).sort_values(["setup", "t"])
    r = q.trades(sig.assign(coin=coin), m)
    return r.assign(days=(r.t_exit - r.t).dt.total_seconds() / 86400)


def job(a):
    coin, what = a
    m, b = candles(coin), resample(candles("BTC"), "1D").close
    bear = b < b.rolling(200).mean()
    bear.index += pd.Timedelta("1D")
    state = q.trend_state(resample(m, "4h"), bear)
    r = youtube(coin, state) if what == "youtube" else classic(coin, what, m, state)
    return r.assign(coin=coin)[["setup", "coin", "rr", "t", "d", "stop_pct", "gross", "days"]]


def table(x):
    win, limit = x.gross > 0, x.setup.isin(["rr_yt_zone", "rr_crt_h4_fvg"])
    per_r = 100 / x.stop_pct
    x["bingx"] = (np.where(limit, .0002, .0007) + np.where(win, .0002, .0007)) * per_r
    x["exness"] = (x.coin.map(lambda c: B.MARKETS[c + "-USDT"].spread) + np.where(limit, 0, B.SLIP) + np.where(win, 0, B.SLIP)) * per_r
    x["swap"] = np.where(x.d == 1, SWAP_LONG, SWAP_SHORT) * x.days * per_r
    rows = []
    for (setup, rr), g in x.sort_values("t").groupby(["setup", "rr"]):
        lo, hi = q.ci(g.t, g.gross.values)
        run = max(map(len, "".join("L" if v <= 0 else "W" for v in g.gross).split("W")))
        rows.append(dict(setup=setup, rr=rr, n=len(g), win=100 * (g.gross > 0).mean(), gross=g.gross.mean(), lo=lo, hi=hi,
                         r_2020_23=g[g.t < q.SPLIT].gross.mean(), r_2024_26=g[g.t >= q.SPLIT].gross.mean(),
                         btc=g[g.coin == "BTC"].gross.mean(), eth=g[g.coin == "ETH"].gross.mean(), cost_bingx=g.bingx.mean(),
                         cost_exness=g.exness.mean(), swap_if_charged=g.swap.mean(), stop_pct=g.stop_pct.median(),
                         days=g.days.mean(), worst_run=run))
    return pd.DataFrame(rows).round(3)


if __name__ == "__main__":
    with Pool(4) as p:
        res = p.map(job, [(c, w) for w in ["youtube", "breakouts", *CRT] for c in ("BTC", "ETH")], chunksize=1)
    out = table(pd.concat(res).query("rr != 2.5").reset_index(drop=True))
    out.to_csv(sys.argv[1], index=False)
    print(out.to_string(index=False))
