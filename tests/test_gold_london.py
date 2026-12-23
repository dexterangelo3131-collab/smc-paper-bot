"""Gold London breakout paper leg (gold_london.py). Offline."""
import pandas as pd
import pytest

from smc_bot import gold_london as G, paper as P


def day(closes, start="2026-12-09"):
    idx = pd.date_range(start, periods=len(closes), freq="1h", tz="UTC")  # winter: London = UTC
    c = pd.Series(closes, index=idx, dtype=float)
    o = c.shift().fillna(c.iloc[0])
    return pd.DataFrame(dict(open=o, high=pd.concat([o, c], axis=1).max(axis=1) + 1, low=pd.concat([o, c], axis=1).min(axis=1) - 1, close=c, volume=1.0))


QUIET = [3600, 3602, 3598, 3600, 3601, 3599, 3600]  # Asian range 3597..3603


def test_first_close_outside_the_range_and_mirror():
    s = G.find(day(QUIET + [3602, 3606, 3590]))
    assert s["direction"] == 1 and s["ref"].hour == 8 and s["dist"] == pytest.approx(3606 - 3597)
    s = G.find(day(QUIET + [3602, 3594, 3610]))
    assert s["direction"] == -1 and s["dist"] == pytest.approx(3603 - 3594)


def test_no_trade_without_a_close_outside_or_after_noon_or_on_weekends():
    assert G.find(day(QUIET + [3602.5] * 5)) is None
    assert G.find(day(QUIET + [3600] * 5 + [3650])) is None
    assert G.find(day(QUIET + [3650], "2026-12-12")) is None


def test_summer_time():
    d = day([3650] + QUIET + [3606], "2026-07-07")  # 00:00 London = 23:00 UTC the day before
    d.index = d.index - pd.Timedelta("2h")
    d.iloc[1, :2] = [3600, 3601]  # the 3650 spike belongs to the day before
    s = G.find(d)
    assert s["direction"] == 1 and s["ref"].tz_convert("Europe/London").hour == 7


def test_scan_opens_one_paper_trade_only_while_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "STATE", tmp_path / "l.json")
    monkeypatch.setattr(P, "JOURNAL", tmp_path / "j.csv")
    d = day(QUIET + [3602, 3606, 3607])
    monkeypatch.setattr(G, "fetch_bingx", lambda *a, **k: d)
    G.scan([], pd.Timestamp("2026-12-09 12:00", tz="UTC"))
    assert not P._load()["open"]
    now = pd.Timestamp("2026-12-09 09:10", tz="UTC")
    log = []
    G.scan(log, now), G.scan(log, now)
    p, = P._load()["open"]
    assert len(log) == 1 and p["entry"] == 3607 and p["stop"] == pytest.approx(3598) and p["target"] == pytest.approx(3634)
