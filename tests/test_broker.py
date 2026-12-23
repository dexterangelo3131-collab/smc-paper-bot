"""Exness sizing and costs (23 Dec 2026). Offline."""
import pytest

from smc_bot import broker as B
from smc_bot import paper as P
from smc_bot import rr_setups as Q


def test_only_coins_exness_lists_are_scanned():
    assert Q.SYMBOLS == ["BTC-USDT", "ETH-USDT"]


def test_lots_never_risk_more_than_asked():
    for sym in B.MARKETS:
        for risk in (0.0011, 0.7, 7.3, 233.0, 499.0, 2342.0):
            for cent in (False, True):
                n, m = B.lots(sym, risk, cent=cent), B.MARKETS[sym]
                if n:
                    assert n >= m.min_lot and n * (m.cent_contract if cent else m.contract) * risk <= 5 + 1e-6
    assert B.lots("BTC-USDT", 250) == 0.02 and B.lots("BTC-USDT", 501) == 0.0
    assert B.lots("ETH-USDT", 30) == 0.16 and B.lots("ETH-USDT", 51) == 0.0  # 0.1 lot minimum
    assert B.lots("NCFXEUR2USD-USDT", 0.0030) == 0.01                       # 30 pips
    assert B.lots("SOL-USDT", 1) is None


def test_size_line_warns_when_the_smallest_order_is_too_big():
    s = B.size_line("BTC-USDT", 46845, 46845 - 2342)
    assert "⚠️" in s and "loses $23.42" in s and "Standard Cent account: 0.21 lots BTCUSDc" in s
    s = B.size_line("ETH-USDT", 1500, 1425)
    assert "⚠️" in s and "Cent" not in s  # Exness does not state the ETHUSDc contract size
    assert B.size_line("BTC-USDT", 46845, 46595) == "Size for $5 risk: 0.02 lots BTCUSD (loses $5.00 at the stop)"
    assert "not set up" in B.size_line("SOL-USDT", 100, 95)


def test_paper_trade_pays_the_exness_spread(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(P, "STATE", tmp_path / "l.json")
    monkeypatch.setattr(P, "JOURNAL", tmp_path / "j.csv")
    t = pd.date_range("2026-12-23", periods=4, freq="15min", tz="UTC")
    d = pd.DataFrame(dict(open=100.0, high=[100, 100, 107, 100], low=99.0, close=100.0), index=t)
    monkeypatch.setattr(P, "fetch_bingx", lambda *a, **k: d)
    P.local_open("BTC-USDT", 1, 100.0, 98.0, 106.0, opened=t[0].isoformat())
    c, = P.local_update()["closed"]
    # half the spread each side, slippage on the market entry only, 2% stop
    assert c["exit_kind"] == "target" and c["r"] == pytest.approx(3 - (0.0004 * 100 + 0.0002 * 106) / 2)


def test_checker_says_when_a_coin_is_not_on_exness(monkeypatch):
    from smc_bot import ask, sniper_models as SM
    monkeypatch.setattr(SM, "load_news", lambda now: None)
    monkeypatch.setattr(SM, "context", lambda *a: dict(d1=1, h4=1, lo=90.0, hi=110.0, pd=0.2, price=100.0))
    monkeypatch.setattr(ask, "_smc_now", lambda *a: [])
    monkeypatch.setattr(ask, "_trend_state", lambda s: (0, "flat"))
    assert "NOT on Exness" in ask.analyze(ask.parse("sol long 100 stop 98 tp 106"))
    m = ask.analyze(ask.parse("btc long 100 stop 98 tp 106"))
    assert "NOT on Exness" not in m and "lots BTCUSD" in m
