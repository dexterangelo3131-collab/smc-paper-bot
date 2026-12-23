"""YouTube setups (yt_setups.py). Offline."""
import numpy as np
import pandas as pd
import pytest

from smc_bot import rr_setups as Q
from smc_bot import yt_setups as Y


def frame(c, tf, wick=.1):
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    wick = wick + .05 * abs(c - o)  # no equal highs: a swing must stand alone
    return pd.DataFrame(dict(open=o, high=np.maximum(o, c) + wick, low=np.minimum(o, c) - wick, close=c, volume=1.0),
                        index=pd.date_range("2026-12-01", periods=len(c), freq=tf, tz="UTC"))


def up_push(after=()):
    """Quiet market, a dip to 98, then a hard push through the last swing high."""
    base = list(100 + .5 * np.sin(np.arange(110) / 3))
    return frame(base + [99.5, 99, 98.5, 98, 104, 105] + list(after), "15min")


def test_zone_long_and_mirror():
    d = up_push()
    z = [x for x in Y.zones(d) if x[0] >= 110 and x[1] == 1]
    assert len(z) == 1
    i, side, entry, stop = z[0]
    assert side == 1 and stop < d.low.iloc[113] < entry < d.close.iloc[i]
    m = pd.DataFrame(dict(open=200 - d.open, high=200 - d.low, low=200 - d.high, close=200 - d.close, volume=1.0), index=d.index)
    j, side2, entry2, stop2 = [x for x in Y.zones(m) if x[0] >= 110 and x[1] == -1][0]
    assert (j, side2) == (i, -1) and entry2 == pytest.approx(200 - entry) and stop2 == pytest.approx(200 - stop)


def test_zone_never_uses_later_candles():
    d = up_push([107, 105, 103, 101, 99, 97, 95, 99, 104, 108])
    full = Y.zones(d)
    for n in range(100, len(d)):
        assert Y.zones(d.iloc[:n]) == [x for x in full if x[0] < n]


def test_find_zone_needs_trend_and_an_untouched_entry():
    d = up_push()
    t0, now = d.index[0], d.index[-1] + pd.Timedelta("20min")
    up = pd.Series([1.0], index=[t0])
    s, = [x for x in Y.find_zone("BTC-USDT", d, up, now) if x.ref >= d.index[110]]
    assert s.limit and s.fill_by > now and s.cancel_px is None and s.kind in Q.EVIDENCE
    assert not [x for x in Y.find_zone("BTC-USDT", d, -up, now) if x.direction == 1]
    touched = up_push([104, 101, 98.3])
    assert not [x for x in Y.find_zone("BTC-USDT", touched, up, touched.index[-1] + pd.Timedelta("20min")) if x.ref == s.ref]
    assert not Y.find_zone("BTC-USDT", d, up, now + pd.Timedelta("2D"))  # order expired


def test_supertrend_flip_needs_the_200_ema():
    c = np.r_[np.linspace(100, 160, 400), np.linspace(159, 150, 10), np.linspace(152, 175, 8)]
    d = frame(c, "4h", wick=.3)
    s, flips = Y.supertrend(d), []
    for n in range(300, len(d) + 1):
        flips += [x for x in Y.find_supertrend("BTC-USDT", d.iloc[:n], None) if x.ref == d.index[n - 1]]
    assert (s[401:] == -1).any() and s[-1] == 1
    assert [x.direction for x in flips] == [1]  # the flip down happens above the EMA: no short
    f = flips[0]
    assert f.stop < f.entry and f.kind in Q.EVIDENCE and f.target(3) - f.entry == pytest.approx(3 * (f.entry - f.stop))


def test_limit_card_without_a_cancel_price(monkeypatch):
    monkeypatch.setattr("smc_bot.sniper_models.context", lambda *a: dict(d1=1, h4=1, lo=90.0, hi=110.0, pd=0.5, price=100.0))
    d = up_push()
    s = Y.find_zone("BTC-USDT", d, pd.Series([1.0], index=[d.index[0]]), d.index[-1] + pd.Timedelta("20min"))[-1]
    m = Q.card(s)
    assert "LIMIT" in m and "trades first" not in m and "since 2020" in m


def test_volatility_breakout():
    c = 100 + .5 * np.sin(np.arange(80) / 3)
    for d in (1, -1):
        f = frame(np.r_[c, c[-1] + 3 * d], "3h")
        s, = Y.find_volatility("BTC-USDT", f, None)
        assert s.direction == d and (s.entry - s.stop) * d > 0 and s.ref == f.index[-1] and s.kind in Q.EVIDENCE
        assert not Y.find_volatility("BTC-USDT", f.iloc[:-1], None)


def test_paper_only_setups_are_not_sent(monkeypatch):
    t = pd.Timestamp("2026-12-22 12:00", tz="UTC")
    flat = frame(100 + .5 * np.sin(np.arange(900) / 3), "1h")
    flat.index = pd.date_range(end=t, periods=900, freq="1h")
    monkeypatch.setattr(Q, "SYMBOLS", ["BTC-USDT"])
    monkeypatch.setattr(Q, "fetch_bingx", lambda *a, **k: flat)
    monkeypatch.setattr("smc_bot.forward_ltf._btc_bear_series", lambda: None)
    monkeypatch.setattr("smc_bot.forward_ltf.trend_state", lambda *a: pd.Series([0.0], index=[flat.index[0]]))
    for n in ("find_breakouts", "find_crt"):
        monkeypatch.setattr(Q, n, lambda *a: [])
    mk = lambda kind: [Q.Signal(kind, "BTC-USDT", 1, float(flat.close.iloc[-1]), 90.0, t, t, [])]
    monkeypatch.setattr(Y, "find_zone", lambda *a: [])
    monkeypatch.setattr(Y, "find_volatility", lambda *a: mk("rr_yt_vol"))
    monkeypatch.setattr(Y, "find_supertrend", lambda *a: mk("rr_yt_st"))
    opened, log = [], []
    monkeypatch.setattr(Q, "_paper", lambda s, *a: opened.append(s.kind) or True)
    sent = Q.scan(log, t - pd.Timedelta("1h"), t + pd.Timedelta("7min"))
    assert not log and sorted(opened) == ["rr_yt_st", "rr_yt_vol"] and [s.kind for s in sent] == ["rr_yt_st"]
