"""Live order flow from BingX public market data (no keys, no orders).

What it reads, live:
- recent public trades  -> aggressive buy vs sell volume, delta, cumulative delta (CVD) trend,
                           large prints ("whale" trades, top 1% by size in the window)
- order book depth      -> bid/ask imbalance within +/- band around mid
- funding rate + open interest -> crowd positioning context

Reality check (stated in the report too): order-book imbalance is easy to spoof and decays in
seconds; it is context, not a signal. The aggressor-delta inside the sweep candle IS backtested
(Binance taker-buy volume, 2020-2026) and its measured effect is reported, not assumed.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

BINGX = "https://open-api.bingx.com"


def _get(path: str, **params):
    for attempt in range(4):
        r = requests.get(BINGX + path, params=params, timeout=15).json()
        if r.get("code") == 0:
            return r["data"]
        time.sleep(1 + attempt)
    raise RuntimeError(f"BingX {path} failed: {r}")


def recent_trades(symbol: str, limit: int = 1000) -> pd.DataFrame:
    d = pd.DataFrame(_get("/openApi/swap/v2/quote/trades", symbol=symbol, limit=limit))
    d["time"] = pd.to_datetime(d["time"].astype("int64"), unit="ms", utc=True)
    d["price"], d["qty"] = d.price.astype(float), d.qty.astype(float)
    # isBuyerMaker True  => the SELLER was the aggressor
    d["side"] = np.where(d.isBuyerMaker, -1, 1)
    d["signed"] = d.side * d.qty
    return d.sort_values("time")


def depth_imbalance(symbol: str, band_pct: float = 0.25, limit: int = 100) -> dict:
    d = _get("/openApi/swap/v2/quote/depth", symbol=symbol, limit=limit)
    bids = np.array(d["bids"], dtype=float)
    asks = np.array(d["asks"], dtype=float)
    mid = (bids[:, 0].max() + asks[:, 0].min()) / 2
    lo, hi = mid * (1 - band_pct / 100), mid * (1 + band_pct / 100)
    bv = bids[bids[:, 0] >= lo, 1].sum()
    av = asks[asks[:, 0] <= hi, 1].sum()
    return {"mid": mid, "bid_vol": bv, "ask_vol": av,
            "imbalance": (bv - av) / (bv + av) if bv + av else float("nan"), "band_pct": band_pct}


def funding_oi(symbol: str) -> dict:
    out = {}
    try:
        p = _get("/openApi/swap/v2/quote/premiumIndex", symbol=symbol)
        p = p[0] if isinstance(p, list) else p
        out["funding_rate_%"] = float(p.get("lastFundingRate", "nan")) * 100
        out["mark"] = float(p.get("markPrice", "nan"))
    except Exception as e:
        out["funding_error"] = str(e)
    try:
        o = _get("/openApi/swap/v2/quote/openInterest", symbol=symbol)
        out["open_interest"] = float(o.get("openInterest", "nan"))
    except Exception as e:
        out["oi_error"] = str(e)
    return out


def snapshot(symbol: str) -> dict:
    tr = recent_trades(symbol)
    buy = tr.qty[tr.side == 1].sum()
    sell = tr.qty[tr.side == -1].sum()
    tot = buy + sell
    big_cut = tr.qty.quantile(0.99)
    big = tr[tr.qty >= big_cut]
    half = len(tr) // 2
    cvd = tr.signed.cumsum().to_numpy()
    snap = {
        "symbol": symbol,
        "window": f"{tr.time.iloc[0]:%H:%M:%S}-{tr.time.iloc[-1]:%H:%M:%S} UTC ({len(tr)} trades)",
        "aggr_buy": buy, "aggr_sell": sell,
        "delta_ratio": (buy - sell) / tot if tot else float("nan"),
        "cvd_slope_2nd_half": float(cvd[-1] - cvd[half]) if len(cvd) > 1 else float("nan"),
        "large_prints_net": float(big.signed.sum()), "large_print_size_min": float(big_cut),
        "last_price": float(tr.price.iloc[-1]),
    }
    snap.update(depth_imbalance(symbol))
    snap.update(funding_oi(symbol))
    return snap


def flow_read(snap: dict, direction: int) -> tuple[str, list[str]]:
    """Plain-language read of live flow vs a proposed trade direction (+1 long, -1 short)."""
    notes = []
    agree = 0
    if np.isfinite(snap["delta_ratio"]):
        s = np.sign(snap["delta_ratio"]) * direction
        notes.append(f"aggressor delta {snap['delta_ratio']:+.2f} ({'with' if s > 0 else 'against'} the trade)")
        agree += s > 0
    if np.isfinite(snap.get("imbalance", np.nan)):
        s = np.sign(snap["imbalance"]) * direction
        notes.append(f"book imbalance {snap['imbalance']:+.2f} within ±{snap['band_pct']}% "
                     f"({'with' if s > 0 else 'against'}; spoofable)")
    if snap.get("large_prints_net"):
        s = np.sign(snap["large_prints_net"]) * direction
        notes.append(f"large prints net {snap['large_prints_net']:+.3f} ({'with' if s > 0 else 'against'})")
        agree += s > 0
    fr = snap.get("funding_rate_%")
    if fr is not None and np.isfinite(fr):
        crowd = "longs paying (crowded long)" if fr > 0.01 else "shorts paying (crowded short)" if fr < -0.01 else "neutral"
        notes.append(f"funding {fr:+.4f}%: {crowd}")
    label = "flow supports" if agree == 2 else "flow mixed" if agree == 1 else "flow against"
    return label, notes
