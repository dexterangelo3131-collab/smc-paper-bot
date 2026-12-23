"""Gold: London breakout of the Asian range, fixed 1:3, closed after a day (paper only, 23 Dec 2026).

The only forex/gold setup out of about 310 variants (research/REPORT_FOREX.md) that stayed positive on data it was not
picked on, and even there the 95% range just touches zero. So it is tracked on paper to collect fresh trades and is
never sent to Telegram.

Rule, all in London time: take the high and low of 00:00-07:00. The first 1h candle between 07:00 and 12:00 that CLOSES
outside that range gives the direction. Enter at the next open, stop at the other side of the range, target 3x the risk,
out after 24 trading hours whatever happens. One trade at a time.
"""
from __future__ import annotations

import pandas as pd

from . import paper as P
from .data import fetch_bingx

SYMBOL, KIND = "NCCOGOLD2USD-USDT", "gold_london"
RR = 3.0
LATE = pd.Timedelta("2h")  # GitHub can run late; after this the price is too far from the tested entry
MIN_STOP = 0.0003          # of price, as tested


def find(h1: pd.DataFrame) -> dict | None:
    """The setup of the last London day in h1 (closed 1h candles, UTC index), or None."""
    lo = h1.index.tz_convert("Europe/London")
    day = lo.normalize()
    d, hour = h1[day == day[-1]], lo.hour[day == day[-1]]
    if day[-1].dayofweek > 4:
        return None
    asia = d[hour < 7]
    if len(asia) < 6:
        return None
    hi, low = float(asia.high.max()), float(asia.low.min())
    for t, b in d[(hour >= 7) & (hour <= 11)].iterrows():
        side = 1 if b.close > hi else -1 if b.close < low else 0
        if side:
            dist = max(abs(float(b.close) - (low if side == 1 else hi)), MIN_STOP * float(b.close))
            return dict(direction=side, dist=dist, ref=t, time=t + pd.Timedelta("1h"))
    return None


def scan(log: list, now: pd.Timestamp | None = None) -> None:
    now = now or pd.Timestamp.now(tz="UTC")
    if any(p["strategy"] == KIND for p in P._load()["open"]):
        return
    raw = fetch_bingx(SYMBOL, "1h", start=(now - pd.Timedelta("3D")).strftime("%Y-%m-%d"), cache=False)
    s = find(raw.iloc[:-1])  # the last candle is still forming
    if s is None or not pd.Timedelta(0) <= now - s["time"] <= LATE:
        return
    d, px = s["direction"], float(raw.close.iloc[-1])
    stop = px - d * s["dist"]
    hold = pd.Timedelta("72h") if now.tz_convert("Europe/London").dayofweek == 4 else pd.Timedelta("24h")  # skip the weekend
    if P.local_open(SYMBOL, d, px, stop, px + d * RR * s["dist"], opened=now.isoformat(), key=f"{KIND}|{s['ref']}", strategy=KIND,
                    expires=(now + hold).isoformat(), note="gold London breakout, 1:3, 24h"):
        log.append(f"OPEN {KIND} {'LONG' if d == 1 else 'SHORT'} @ {px:.2f}, stop {stop:.2f}")
