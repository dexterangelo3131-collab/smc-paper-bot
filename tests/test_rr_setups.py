"""Fixed 1:2 to 1:3 setups (22 Dec 2026). Offline."""
import numpy as np
import pandas as pd
import pytest

from smc_bot import paper as P
from smc_bot import rr_setups as Q

NOW = pd.Timestamp("2026-12-22 12:07", tz="UTC")


def sig(sym="BTC-USDT", d=1, kind="rr_break_4h", entry=100.0, stop=96.0, **k):
    t = NOW.floor("4h")
    return Q.Signal(kind, sym, d, entry, stop, t, t - pd.Timedelta("4h"), [(True, "x")], **k)


def h1(last, low=99.0, high=101.0):
    idx = pd.date_range(NOW.floor("4h") - pd.Timedelta("5h"), NOW, freq="1h")
    d = pd.DataFrame(dict(open=100.0, high=high, low=low, close=100.0, volume=1.0), index=idx)
    d.iloc[-1, d.columns.get_loc("close")] = last
    return d


def test_targets_are_exact_multiples():
    for s in (sig(), sig(d=-1, stop=104.0)):
        for rr in (2, 3):
            assert abs(s.target(rr) - s.entry) == pytest.approx(rr * abs(s.entry - s.stop))
            assert (s.target(rr) - s.entry) * s.direction > 0


def test_only_tradable_while_the_ratio_is_still_there():
    s = sig()
    assert Q.tradable(s, h1(100.5), NOW).entry == 100.5  # repriced: targets follow the price you can get
    assert Q.tradable(s, h1(101.5), NOW) is None          # ran more than 0.25R
    assert Q.tradable(s, h1(97.5), NOW) is None           # over half way to the stop
    assert Q.tradable(s, h1(100.0, low=95.9), NOW) is None  # stop was touched
    lim = sig(entry=99.0, limit=True, fill_by=NOW + pd.Timedelta("3h"), cancel_px=110.0)
    assert Q.tradable(lim, h1(100.0), NOW) is lim


def test_pick_one_per_coin_two_per_run_quiet_24h():
    f = [sig(), sig(kind="rr_crt_d1"), sig("ETH-USDT"), sig("SOL-USDT")]
    send, held = Q.pick(f, {}, NOW)
    assert [(s.sym, s.kind) for s in send] == [("BTC-USDT", "rr_break_4h"), ("ETH-USDT", "rr_break_4h")]
    assert [s.sym for s in held] == ["SOL-USDT"]
    assert Q.pick([sig()], {"BTC-USDT|1": (NOW - pd.Timedelta("23h")).isoformat()}, NOW)[0] == []
    assert len(Q.pick([sig()], {"BTC-USDT|1": (NOW - pd.Timedelta("24h")).isoformat()}, NOW)[0]) == 1


def test_card(monkeypatch):
    monkeypatch.setattr("smc_bot.sniper_models.context", lambda *a: dict(d1=1, h4=-1, lo=90.0, hi=110.0, pd=0.5, price=100.0))
    monkeypatch.setattr("smc_bot.sniper_models.load_news", lambda now: None)
    sent = {}
    m = Q.alerts([sig(), sig("ETH-USDT"), sig("SOL-USDT")], sent, NOW)
    assert len(m) == 2 and "Target 1:2: 108" in m[0] and "Target 1:3: 112" in m[0]
    assert "likely the same bet: SOL long" in m[1] and m[0].chart["targets"] == [108.0, 112.0]
    assert Q.alerts([sig("SOL-USDT")], sent, NOW) == []


def test_paper_trade_is_one_to_three_and_not_doubled(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "STATE", tmp_path / "l.json")
    monkeypatch.setattr(P, "JOURNAL", tmp_path / "j.csv")
    log = []
    assert Q._paper(sig(), NOW, log) and not Q._paper(sig(entry=100.2), NOW, log)
    p = P._load()["open"][0]
    assert (p["target"] - p["entry"]) / (p["entry"] - p["stop"]) == pytest.approx(3) and len(log) == 1


def test_limit_order_life(monkeypatch):
    t0 = pd.Timestamp("2026-12-22 12:00", tz="UTC")
    p = dict(symbol="X", direction=1, entry=99.0, stop=97.0, target=105.0, opened=str(t0), limit=True, cancel_px=104.0,
             fill_by=str(t0 + pd.Timedelta("5min")), expires=str(t0 + pd.Timedelta("1D")))

    def bars(rows):
        d = pd.DataFrame(rows, columns=["low", "high"], index=pd.date_range(t0, periods=len(rows), freq="1min"), dtype=float)
        d["close"] = d.low
        monkeypatch.setattr(P, "fetch_bingx", lambda *a, **k: d)
    bars([(100, 101)] * 8)
    assert P._walk_limit(dict(p), .0005, .0002)[0] == "missed"  # not filled in time
    bars([(100, 101), (100, 104), (98, 101), (100, 106), (100, 100)])
    assert P._walk_limit(dict(p), .0005, .0002)[0] == "missed"  # ran without us first
    bars([(100, 101), (98.5, 106), (100, 101), (100, 105), (100, 100)])
    st, (t, px, how, _) = P._walk_limit(dict(p), .0005, .0002)
    assert (st, px, how) == ("closed", 105.0, "target") and t == t0 + pd.Timedelta("3min")  # never paid on the fill minute


def test_breakout_detector():
    idx = pd.date_range("2026-11-01", periods=160, freq="4h", tz="UTC")
    c = 100 + np.sin(np.arange(160) / 5)
    c[-1] = 106
    d = pd.DataFrame(dict(open=c, high=c + .3, low=c - .3, close=c, volume=1.0), index=idx)
    s, = Q.find_breakouts("BTC-USDT", None, d, None, NOW)
    assert s.kind == "rr_break_4h" and s.stop < 106 and s.time == idx[-1] + pd.Timedelta("4h")
