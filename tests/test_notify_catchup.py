"""Alerts + downtime catch-up (17 Dec 2026). Offline: no network, no Telegram."""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from smc_bot import forward_ptrend_ls as L
from smc_bot import notify, paper as P


def _iso(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "STATE", tmp_path / "paper_ledger.json")
    monkeypatch.setattr(P, "JOURNAL", tmp_path / "paper_journal.csv")
    monkeypatch.setattr(notify, "STATE", tmp_path / "notify_state.json")
    monkeypatch.setattr(notify, "ENV", tmp_path / ".env")


def _bars(n=160, breakout_at=-3):
    idx = pd.date_range("2026-11-01", periods=n, freq="4h", tz="UTC")
    c = 100 + np.sin(np.arange(n) / 5)  # range 99..101
    c[breakout_at:] = 106  # breakout 3 candles ago, holds
    d = pd.DataFrame({"open": c, "high": c + 0.3, "low": c - 0.3, "close": c, "volume": 1.0}, index=idx)
    return d


def test_catch_up_late_entry(tmp_path, monkeypatch):
    _iso(tmp_path, monkeypatch)
    d = _bars()
    bar = d.index[-3]
    m = pd.DataFrame({"open": 106.5, "high": 106.8, "low": 105.5, "close": 106.5, "volume": 1.0},
                     index=pd.date_range(bar + pd.Timedelta("4h"), periods=40, freq="15min", tz="UTC"))
    monkeypatch.setattr(L, "fetch_bingx", lambda *a, **k: m)
    log = []
    assert L.signal(d, False) is None  # latest candle is not a fresh breakout
    assert L._catch_up("BTC-USDT", d, False, bar - pd.Timedelta("1h"), log)
    pos = P._load()["open"][0]
    assert "LATE ENTRY" in pos["note"] and pos["direction"] == 1 and pos["entry"] == 106.5
    assert log[0].startswith("OPEN ptrend4h_ls")
    # bot was running when that candle closed -> nothing
    P.STATE.unlink()
    assert not L._catch_up("BTC-USDT", d, False, bar + pd.Timedelta("5h"), [])


def test_catch_up_skips_when_stop_hit(tmp_path, monkeypatch):
    _iso(tmp_path, monkeypatch)
    d = _bars()
    bar = d.index[-3]
    m = pd.DataFrame({"open": 106.0, "high": 106.2, "low": 90.0, "close": 106.0, "volume": 1.0},
                     index=pd.date_range(bar + pd.Timedelta("4h"), periods=4, freq="15min", tz="UTC"))
    monkeypatch.setattr(L, "fetch_bingx", lambda *a, **k: m)
    log = []
    assert L._catch_up("BTC-USDT", d, False, bar - pd.Timedelta("1h"), log)
    assert not P._load()["open"] and "stop already hit" in log[0]


def test_notify_messages_and_heartbeat(tmp_path, monkeypatch):
    _iso(tmp_path, monkeypatch)
    sent = []
    monkeypatch.setattr(notify, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(notify, "enabled", lambda: True)
    led = {"balance": 1004.2, "open": [1], "closed": []}
    closed = [dict(strategy="ptrend4h_ls", symbol="ETH-USDT", direction=1, exit_kind="stop", exit=1500, r=1.8, pnl=9.0)]
    now = datetime(2026, 12, 18, 2, 0, tzinfo=timezone.utc)  # 10 AM SGT
    monkeypatch.setattr("smc_bot.sniper._live_heads_up", lambda *a, **k: [])
    monkeypatch.setattr("smc_bot.sniper_models.run", lambda *a, **k: [])
    monkeypatch.setattr("smc_bot.sniper_models.context", lambda *a, **k: dict(d1=1, h4=1, lo=40000.0, hi=60000.0, pd=0.6, price=50000.0))
    msgs = notify.after_run(["OPEN ptrend4h_ls BTC-USDT LONG @ 50000, stop 47000"], closed,
                            {"status": "OK"}, led, now=now, missed_hours=9)
    assert not any("CLOSE ptrend" in m for m in msgs)  # paper ledger is silent
    assert any(m.startswith("A+ SETUP [BEST EVIDENCE] BTC LONG") and "Confirmations" in m for m in msgs)
    assert any("not running for about 9 h" in m for m in msgs)
    assert any("Morning check" in m for m in msgs)
    # same day again: no heartbeat, no trade -> nothing; one WARN is not alerted
    assert notify.after_run([], [], {"status": "WARN"}, led, now=now) == []
    a = notify.after_run([], [], {"status": "ALERT", "consecutive_failures": 3, "last_errors": ["x error"]}, led, now=now)
    assert len(a) == 1 and "ALERT" in a[0]
    assert notify.after_run([], [], {"status": "ALERT"}, led, now=now) == []  # not repeated every hour
    assert "recovered" in notify.after_run([], [], {"status": "OK"}, led, now=now)[0]
    assert len(sent) == 5


def test_send_never_raises_without_setup(tmp_path, monkeypatch):
    _iso(tmp_path, monkeypatch)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert notify.send("x") is False and not notify.enabled()
    monkeypatch.setattr("smc_bot.sniper._live_heads_up", lambda *a, **k: [])
    monkeypatch.setattr("smc_bot.sniper_models.run", lambda *a, **k: [])
    monkeypatch.setattr("smc_bot.sniper_models.context", lambda *a, **k: dict(d1=1, h4=1, lo=1.0, hi=20.0, pd=0.6, price=10.0))
    assert notify.after_run(["OPEN trend BTC-USDT LONG @ 10, stop 9"], [], {"status": "OK"}, {"balance": 1, "open": [], "closed": []})  # builds, sends nothing


def test_auto_chat_id_locks_first_private_chat(tmp_path, monkeypatch):
    _iso(tmp_path, monkeypatch)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    class R:
        def __init__(self, j): self._j = j
        def json(self): return self._j
    upd = {"ok": True, "result": [{"message": {"chat": {"id": 42, "type": "private"}}},
                                  {"message": {"chat": {"id": 7, "type": "private"}}}]}
    monkeypatch.setattr(notify.requests, "get", lambda *a, **k: R(upd))
    assert notify._creds() == ("t", "42")
    upd["result"] = [{"message": {"chat": {"id": 7, "type": "private"}}}]
    assert notify._creds() == ("t", "42")  # locked, a later stranger can't take over


def test_heads_up_once_per_level():
    from smc_bot import sniper
    idx = pd.date_range("2026-11-01", periods=160, freq="4h", tz="UTC")
    c = 100 + np.sin(np.arange(160) / 5)
    c[-1] = 100.9  # just under the ~101.3 high
    d = pd.DataFrame({"open": c, "high": c + 0.3, "low": c - 0.3, "close": c, "volume": 1.0}, index=idx)
    seen = {}
    m = sniper.heads_up({"BTC-USDT": d}, False, seen)
    assert len(m) == 1 and "HEADS-UP [BEST EVIDENCE] BTC" in m[0] and "LONG" in m[0]
    assert sniper.heads_up({"BTC-USDT": d}, False, seen) == []  # not repeated


def test_entry_cards_grades(monkeypatch):
    from smc_bot import sniper
    monkeypatch.setattr("smc_bot.sniper_models.context", lambda *a, **k: dict(d1=-1, h4=-1, lo=50.0, hi=1500.0, pd=0.5, price=57.0))
    log = ["OPEN ltf_sweep ETH-USDT SHORT @ 1466, stop 1490",
           "OPEN ptrend4h_ls SOL-USDT SHORT @ 57 (late: signal 56 while bot was off), stop 60",
           "OPEN m15 BTC-USDT LONG @ 45000", "ptrend4h_ls BTC-USDT error: x"]
    cards = sniper.entry_cards(log)
    assert len(cards) == 2 and cards[0].startswith("WATCH [UNPROVEN] ETH SHORT") and "UNPROVEN HEDGE" in cards[1]
    assert "offline" in cards[1] and "Confirmations" in cards[0] and "❌" in cards[1]


def test_wide_line_format():
    from smc_bot import wide_scan as W
    h = dict(kind="crt", sym="ADA-USDT", name="ADA", dir=-1, entry=0.1284, stop=0.1305, t=pd.Timestamp("2026-12-17 16:00", tz="UTC"),
             tf="H4", target=0.1247, bias=True, kz=False)
    ln = W._line(h)
    assert ln.startswith("• ADA SHORT 00:00 SGT: H4 CRT") and "bias ✅" in ln and "killzone ❌" in ln


def test_ask_parse():
    from smc_bot.ask import parse
    q = parse("BTC long 97200 stop 96400 tp 99000")
    assert q["sym"] == "BTC-USDT" and q["dir"] == 1 and q["entry"] == 97200 and q["stop"] == 96400 and q["tps"] == [99000]
    q = parse("eurusd sell sl 1.0710")
    assert q["sym"] == "NCFXEUR2USD-USDT" and q["dir"] == -1 and q["entry"] is None and q["fx"]
    assert parse("gold buy 3650 sl 3640")["sym"] == "NCCOGOLD2USD-USDT"
    assert "error" in parse("sol long 57") and parse("what's up") is None
