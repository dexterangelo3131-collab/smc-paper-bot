"""Does the setup add anything, or is it just the market drifting? Run after rr_study.py.

  python research/rr_checks.py DATA_DIR OUT_DIR

Random control: same coin, direction, stop % and target.
  breakouts               : entry at any random hour of the coin's history (is it just crypto going up?). A window around
                            the signal would be unfair: the hours BEFORE a breakout already contain the run-up.
  '| with 4h trend' setups: a random hour within 45 days inside the same 4h trend state, so it isolates the entry.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rr_study as Q  # noqa: E402

KEEP = ["4h 120-bar breakout LONG, 3 ATR stop", "4h 120-bar breakout SHORT (bear), 3 ATR stop", "Daily 20-day breakout LONG, 3 ATR stop",
        "H4 CRT, fvg_retrace | with 4h trend", "H4 CRT, ltf_choch | with 4h trend", "D1 CRT, close | with 4h trend",
        "H4 CRT, close | with 4h trend", "15min sweep->CHoCH | with 4h trend"]
REPS = 20


def control(a):
    src, out, coin = a
    m1 = pd.read_parquet(f"{src}/{coin}.parquet")
    o, h, l, c = (m1[k].to_numpy() for k in ("open", "high", "low", "close"))
    d = Q.resample(pd.read_parquet(f"{src}/BTC.parquet", columns=["open", "high", "low", "close", "volume"]), "1D").close
    bear = d < d.rolling(200).mean()
    bear.index = bear.index + pd.Timedelta("1D")
    st = Q.trend_state(Q.resample(m1, "4h"), bear)
    hrs = pd.date_range(m1.index[0].ceil("h"), m1.index[-1].floor("h") - pd.Timedelta("1D"), freq="h")
    pos, state = m1.index.searchsorted(hrs), st.reindex(hrs, method="ffill").fillna(0).values
    tr = pd.read_parquet(f"{out}/trades.parquet")
    tr = tr[(tr.coin == coin) & tr.setup.isin(KEEP)]
    hold = pd.read_parquet(f"{out}/signals.parquet").groupby("setup").hold.first()
    rng, rows = np.random.default_rng(3), []
    for s in tr.itertuples():
        if "with 4h trend" in s.setup:
            a, b = hrs.searchsorted(s.t - pd.Timedelta("45D")), hrs.searchsorted(s.t + pd.Timedelta("45D"))
            ix = np.arange(a, b)[state[a:b] == s.d]
        else:
            ix = np.arange(len(hrs))
        if not len(ix):
            continue
        g = [Q.walk(o, h, l, c, i, s.d, o[i], o[i] * (1 - s.d * s.stop_pct / 100), s.rr, hold[s.setup], False, 0)[2]
             for i in pos[rng.choice(ix, REPS)]]
        rows.append((s.setup, s.rr, s.t, s.d, s.gross, np.mean(g)))
    return pd.DataFrame(rows, columns=["setup", "rr", "t", "d", "gross", "rand"])


if __name__ == "__main__":
    src, out = sys.argv[1:3]
    with Pool(4) as p:
        x = pd.concat(p.map(control, [(src, out, c) for c in Q.COINS], chunksize=1))
    rows = []
    for (s, rr), g in x.groupby(["setup", "rr"]):
        lo, hi = Q.ci(g.t, (g.gross - g.rand).values)
        z = g.sort_values("t").gross.values <= 0
        streak = max((len(k) for k in "".join("1" if v else "0" for v in z).split("0")), default=0)
        rows.append(dict(setup=s, rr=rr, n=len(g), gross=g.gross.mean(), random=g["rand"].mean(), diff=(g.gross - g["rand"]).mean(), lo=lo, hi=hi,
                         long_n=int((g.d == 1).sum()), long_R=g[g.d == 1].gross.mean(), short_R=g[g.d == -1].gross.mean(), worst_losing_run=streak,
                         **{str(y): round(v, 2) for y, v in g.groupby(g.t.dt.year).gross.mean().items()}))
    r = pd.DataFrame(rows)
    r.to_csv(f"{out}/checks.csv", index=False)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_colwidth", 50)
    print(r.round(2).to_string())
