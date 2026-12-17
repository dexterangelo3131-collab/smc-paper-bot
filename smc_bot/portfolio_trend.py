"""Portfolio trend following on daily crypto bars (research + live signal). Paper only.

Why this family: it is the only one in REPORT.md that stayed positive across parameter sets,
and the academic evidence for crypto time-series momentum is the strongest of anything we
looked at (Liu & Tsyvinski 2021, RFS; Moskowitz, Ooi & Pedersen 2012 for other assets).
Holding periods are weeks, so BingX fees are a few hundredths of an R instead of 0.1-0.5R.

Rules (all decided on the close of a completed UTC daily candle, executed at the next open):
  entry   : close > highest high of the previous `n_entry` days            (Donchian breakout)
  regime  : optional, BTC close > BTC 200-day SMA (no new longs in a BTC bear market)
  stop    : initial and trailing stop at `atr_k` x ATR(20) below the highest close since entry
  exit    : daily close below the trailing stop -> sell next open
  sizing  : risk `risk` of equity per trade (distance to the stop), capped at `max_pos` of equity
            notional per coin and `max_gross` total; skip new entries when the cap is full
  costs   : taker fee + slippage on both sides, plus perpetual funding on the notional held
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .smc import atr

TAKER = 0.0005
SLIP = 0.0002


@dataclass
class TrendCfg:
    n_entry: int = 20
    atr_k: float = 4.0
    regime: bool = False          # BTC > SMA(regime_len) required for new longs
    regime_len: int = 200
    risk: float = 0.005           # 0.5% of equity per trade
    max_pos: float = 0.25         # notional cap per coin, fraction of equity
    max_gross: float = 1.5        # total notional cap, fraction of equity
    funding_daily: float = 0.0003 # fallback funding cost per day on longs (0.01% x 3) when no series
    name: str = ""

    def label(self) -> str:
        return self.name or f"{self.n_entry}d/{self.atr_k:g}ATR{'/regime' if self.regime else ''}"


def _prep(d: pd.DataFrame, cfg: TrendCfg) -> pd.DataFrame:
    x = pd.DataFrame(index=d.index)
    x["open"], x["close"] = d.open, d.close
    x["hi_n"] = d.high.rolling(cfg.n_entry).max().shift(1)
    x["atr"] = atr(d, 20)
    return x


def simulate(px: dict[str, pd.DataFrame], cfg: TrendCfg, start=None, end=None,
             funding: dict[str, pd.Series] | None = None, equity0: float = 1_000.0):
    """Daily event-driven portfolio. Returns (trades DataFrame, daily equity Series)."""
    btc = px["BTC"].close
    sma = btc.rolling(cfg.regime_len).mean()
    bull = (btc > sma)
    prep = {s: _prep(d, cfg) for s, d in px.items()}
    days = btc.index
    if start is not None:
        days = days[days >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        days = days[days < pd.Timestamp(end, tz="UTC")]
    fund_daily = {}
    if funding:
        for s, f in funding.items():
            fund_daily[s] = f.groupby(f.index.floor("D")).sum()
    eq, cash_pnl = equity0, 0.0
    pos: dict[str, dict] = {}
    trades, curve = [], []
    pending: list[tuple[str, float]] = []  # entries to fill at today's open
    exits: list[str] = []
    for t in days:
        # 1) fills at today's open
        for s in exits:
            p = pos.pop(s)
            o = prep[s].at[t, "open"] if t in prep[s].index else p["last"]
            gross = (o - p["entry"]) * p["qty"]
            fee = (TAKER + SLIP) * o * p["qty"]
            pnl = gross - fee - p["fees"] - p["funding"]
            eq += gross - fee  # entry fee and funding already taken from equity
            trades.append(dict(symbol=s, entry_time=p["t"], exit_time=t, entry=p["entry"], exit=o,
                               r=pnl / p["risk_usd"], ret=pnl / (p["entry"] * p["qty"]), pnl=pnl,
                               days=(t - p["t"]).days, funding=p["funding"], risk_usd=p["risk_usd"]))
        exits = []
        for s, stop in pending:
            if s in pos or t not in prep[s].index:
                continue
            o = prep[s].at[t, "open"]
            dist = (o - stop) / o
            if dist <= 0:
                continue
            notional = min(cfg.risk * eq / dist, cfg.max_pos * eq)
            gross_now = sum(p["qty"] * p["last"] for p in pos.values())
            notional = min(notional, cfg.max_gross * eq - gross_now)
            if notional < 0.02 * eq:  # cap full
                continue
            qty = notional / o
            fee = (TAKER + SLIP) * notional
            eq -= fee
            pos[s] = dict(entry=o, qty=qty, stop=stop, ext=o, t=t, risk_usd=qty * (o - stop), fees=fee,
                          funding=0.0, last=o)
        pending = []
        # 2) mark to market at today's close, funding, stops
        mtm = 0.0
        for s, p in pos.items():
            x = prep[s]
            if t not in x.index:
                continue
            c, a = x.at[t, "close"], x.at[t, "atr"]
            f = fund_daily.get(s)
            # funding series are summed per UTC day: charge them once, on the day's first bar
            fr = (f.get(t, np.nan if t == t.floor("D") else 0.0) if f is not None else np.nan)
            if np.isnan(fr):
                fr = cfg.funding_daily
            fc = fr * p["qty"] * c
            p["funding"] += fc
            eq -= fc
            p["ext"] = max(p["ext"], c)
            if not np.isnan(a):
                p["stop"] = max(p["stop"], p["ext"] - cfg.atr_k * a)
            p["last"] = c
            if c < p["stop"]:
                exits.append(s)
        for s, p in pos.items():
            mtm += (p["last"] - p["entry"]) * p["qty"]
        curve.append((t, eq + mtm))
        # 3) new signals at today's close
        if cfg.regime and not bool(bull.get(t, False)):
            continue
        for s, x in prep.items():
            if s in pos or t not in x.index:
                continue
            c, h, a = x.at[t, "close"], x.at[t, "hi_n"], x.at[t, "atr"]
            if np.isnan(h) or np.isnan(a):
                continue
            if c > h:
                pending.append((s, c - cfg.atr_k * a))
        pending.sort(key=lambda z: z[0] != "BTC")
    tr = pd.DataFrame(trades)
    curve = pd.Series(dict(curve)).sort_index()
    return tr, curve


def live_state(px: dict[str, pd.DataFrame], cfg: TrendCfg) -> list[dict]:
    """Per-coin status on the last COMPLETED daily candle: in-trend / new breakout / flat."""
    btc = px["BTC"].close
    bull = bool(btc.iloc[-1] > btc.rolling(cfg.regime_len).mean().iloc[-1])
    out = []
    for s, d in px.items():
        x = _prep(d, cfg)
        c, h, a = x.close.iloc[-1], x.hi_n.iloc[-1], x.atr.iloc[-1]
        sig = bool(c > h) and (bull or not cfg.regime)
        out.append(dict(symbol=s, close=float(c), breakout_level=float(h), atr=float(a),
                        new_breakout=sig, stop=float(c - cfg.atr_k * a) if sig else None,
                        regime_ok=bull or not cfg.regime))
    return out
