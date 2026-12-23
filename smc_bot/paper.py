"""Paper execution. Two modes, neither can touch real money:

1. local  - a JSON ledger simulated from BingX public prices. No keys needed.
2. demo   - BingX VST (virtual USDT demo account) through ccxt sandbox mode. Needs a BingX API key
            in a local .env file (BINGX_API_KEY / BINGX_SECRET). The code refuses to run unless every
            endpoint ccxt would call is the open-api-vst host.

Keys never go in chat, in code or in git. .env is git-ignored.
"""
from __future__ import annotations

import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import broker as B
from .data import fetch_bingx

STATE = Path(__file__).resolve().parent.parent / "data" / "paper_ledger.json"
JOURNAL = Path(__file__).resolve().parent.parent / "data" / "paper_journal.csv"


def _load() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    # Defaults match the user's own sheet: $1,000 account, 0.5% ($5) risk per trade.
    return {"balance": 1_000.0, "risk_pct": 0.5, "open": [], "closed": []}


def _save(s: dict):
    STATE.write_text(json.dumps(s, indent=2, default=str))
    if s["closed"]:
        pd.DataFrame(s["closed"]).to_csv(JOURNAL, index=False)


def local_open(symbol: str, direction: int, entry: float, stop: float, target: float | None, note: str = "",
               opened: str | None = None, key: str | None = None, expires: str | None = None,
               strategy: str = "manual", fee_entry: float | None = None, limit: bool = False, fill_by: str | None = None,
               cancel_px: float | None = None) -> dict | None:
    """Open a paper position. key de-duplicates (same setup never opened twice).
    target=None means a trailing-stop trade (trend following); the stop is moved by local_update.
    limit=True is a resting order: dropped if not filled by fill_by, or if cancel_px trades before the fill."""
    s = _load()
    key = key or f"{symbol}|{opened}|{direction}"
    if any(p.get("key") == key for p in s["open"] + s["closed"]):
        return None
    risk_usd = s["balance"] * s["risk_pct"] / 100
    qty = risk_usd / abs(entry - stop)
    fee_entry = B.side_cost(symbol, market=not limit) if fee_entry is None else fee_entry
    pos = dict(key=key, strategy=strategy, symbol=symbol, direction=direction, entry=entry, stop=stop,
               target=target, qty=qty, risk_usd=risk_usd, fee_entry=fee_entry,
               opened=opened or datetime.now(timezone.utc).isoformat(), expires=expires, note=note)
    if limit:
        pos.update(limit=True, fill_by=fill_by, cancel_px=cancel_px)
    s["open"].append(pos)
    _save(s)
    return pos


def _walk_limit(p: dict, stop_cost: float, target_cost: float):
    """Resting-limit trades (m15, FVG retraces): replay 1-minute candles so a target hit BEFORE the fill can't count.
    Fill = a 1m candle trades THROUGH the entry (a touch is not a fill). The fill candle can stop us out
    but can't pay the target. Returns ('open', None) | ('missed', t) | ('closed', (t, px, how, fee))."""
    d = p["direction"]
    opened = pd.Timestamp(p["opened"])
    px = fetch_bingx(p["symbol"], "1m", start=str(opened.date()), cache=False)
    px = px[px.index >= opened.floor("1min")].iloc[:-1]  # last 1m bar still forming
    exp = pd.Timestamp(p["expires"]) if p.get("expires") else None
    fill_by = pd.Timestamp(p["fill_by"]) if p.get("fill_by") else exp
    cancel = p.get("cancel_px")
    filled = pd.Timestamp(p["filled_at"]) if p.get("filled_at") else None
    for t, b in px.iterrows():
        if filled is None:
            if (d == 1 and b.low < p["entry"]) or (d == -1 and b.high > p["entry"]):
                filled = t
                p["filled_at"] = str(t)
                if (d == 1 and b.low <= p["stop"]) or (d == -1 and b.high >= p["stop"]):
                    return "closed", (t, p["stop"], "stop", stop_cost)
                continue
            if cancel is not None and ((d == 1 and b.high >= cancel) or (d == -1 and b.low <= cancel)):
                return "missed", t
            if fill_by is not None and t + pd.Timedelta("1min") >= fill_by:
                return "missed", t
            continue
        if t <= filled:
            continue
        if (d == 1 and b.low <= p["stop"]) or (d == -1 and b.high >= p["stop"]):
            return "closed", (t, p["stop"], "stop", stop_cost)
        if p["target"] is not None and ((d == 1 and b.high >= p["target"]) or (d == -1 and b.low <= p["target"])):
            return "closed", (t, p["target"], "target", target_cost)
        if exp is not None and t + pd.Timedelta("1min") >= exp:
            return "closed", (t, b.close, "time", stop_cost)
    return "open", None


def local_update(trail_fn=None) -> dict:
    """Walk closed candles since each position opened: stop first, then target, then expiry.
    Limit-entry trades (m15) are replayed on 1m candles from the fill (see _walk_limit); others on 15m.
    Costs are the broker's (broker.side_cost): half the spread a side, plus slippage on stops and time exits.
    trail_fn(symbol) -> new trailing stop for target-less (trend) trades."""
    s = _load()
    still = []
    for p in s["open"]:
        d = p["direction"]
        stop_cost, target_cost = B.side_cost(p["symbol"], market=True), B.side_cost(p["symbol"], market=False)
        if p.get("strategy") == "m15" or p.get("limit"):
            state, info = _walk_limit(p, stop_cost, target_cost)
            if state == "missed":  # limit never traded through before expiry: no trade, no P&L
                s.setdefault("missed", []).append({**p, "missed_at": str(info)})
                continue
            if state == "open":
                still.append(p)
                continue
            closed = info
        else:
            opened = pd.Timestamp(p["opened"])
            px = fetch_bingx(p["symbol"], "15m", start=str(opened.date()), cache=False)
            px = px[px.index >= opened.floor("15min")].iloc[:-1]  # last bar still forming
            if p["target"] is None and trail_fn is not None:
                # strategy-aware trailing (ptrend uses 3 ATR, trend 4 ATR); one-arg callables still work
                if len(inspect.signature(trail_fn).parameters) >= 2:
                    ns = trail_fn(p["symbol"], p.get("strategy"))
                else:
                    ns = trail_fn(p["symbol"])
                if ns is not None:
                    p["stop"] = max(p["stop"], ns) if d == 1 else min(p["stop"], ns)
            closed = None
            for t, b in px.iterrows():
                if (d == 1 and b.low <= p["stop"]) or (d == -1 and b.high >= p["stop"]):
                    closed = (t, p["stop"], "stop", stop_cost)
                    break
                if p["target"] is not None and ((d == 1 and b.high >= p["target"]) or (d == -1 and b.low <= p["target"])):
                    closed = (t, p["target"], "target", target_cost)
                    break
                if p.get("expires") and t + pd.Timedelta("15min") >= pd.Timestamp(p["expires"]):
                    closed = (t, b.close, "time", stop_cost)
                    break
        if closed:
            t, xp, how, fx = closed
            gross = (xp - p["entry"]) * d * p["qty"]
            fees = p.get("fee_entry", stop_cost) * p["entry"] * p["qty"] + fx * xp * p["qty"]
            pnl = gross - fees
            s["balance"] += pnl
            s["closed"].append({**p, "closed": str(t), "exit": xp, "exit_kind": how, "pnl": pnl,
                                "r": pnl / p["risk_usd"], "win": pnl > 0})
        else:
            still.append(p)
    s["open"] = still
    _save(s)
    return s


# ---------------------------------------------------------------- BingX VST demo
def _demo_exchange():
    import ccxt
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    key, sec = os.getenv("BINGX_API_KEY"), os.getenv("BINGX_SECRET")
    if not key or not sec:
        raise SystemExit("Put BINGX_API_KEY and BINGX_SECRET in trading-bot/.env (see .env.example).")
    ex = ccxt.bingx({"apiKey": key, "secret": sec, "options": {"defaultType": "swap"}})
    ex.set_sandbox_mode(True)
    for k, url in ex.urls["api"].items():
        if "open-api-vst" not in url:
            raise SystemExit(f"SAFETY STOP: endpoint {k} -> {url} is not the VST demo host.")
    return ex


def demo_balance() -> dict:
    ex = _demo_exchange()
    return ex.fetch_balance()


def demo_open(symbol: str, direction: int, stop: float, target: float, risk_usdt: float) -> dict:
    """Market order on the VST demo account with exchange-side stop loss and take profit."""
    ex = _demo_exchange()
    mkt = ex.market(symbol)  # e.g. 'BTC/USDT:USDT'
    last = ex.fetch_ticker(symbol)["last"]
    qty = float(ex.amount_to_precision(symbol, risk_usdt / abs(last - stop)))
    if qty <= 0 or (mkt.get("limits", {}).get("amount", {}).get("min") or 0) > qty:
        raise SystemExit(f"Size {qty} below the market minimum: raise risk or skip.")
    side = "buy" if direction == 1 else "sell"
    params = {"stopLoss": {"triggerPrice": stop}, "takeProfit": {"triggerPrice": target}}
    return ex.create_order(symbol, "market", side, qty, None, params)
