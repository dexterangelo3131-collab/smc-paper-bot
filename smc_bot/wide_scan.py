"""Wide scan (17 Dec 2026): every liquid BingX crypto perp + G10 forex + gold/silver, after each 4h close.

Only the higher-timeframe models run here (they can only change when a 4h or daily candle closes):
  - 4h 120-bar breakout (trend). Proven ONLY on BTC/ETH/SOL/BNB/XRP; on any other coin it is WATCH at most:
    the same rules on a 20-coin universe had a -63% drawdown.
  - CRT on D1 / H4 (the weekly-sweep daily CRT is WATCH; the rest are FYI: no edge after fees).
The low-timeframe models (rule sheet, ICT 2022, Mech, sweep->CHoCH) stay on the core watchlist every hour.
One digest per scan. Paper only: nothing here trades.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from .data import BINGX, resample

U5 = {"BTC-USDT", "ETH-USDT", "SOL-USDT", "BNB-USDT", "XRP-USDT"}
G10 = {"USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF"}
METALS = {"NCCOGOLD2USD-USDT": "XAUUSD", "NCCOXAG2USD-USDT": "XAGUSD"}
_FX = re.compile(r"^NCFX([A-Z]{3})2([A-Z]{3})-USDT$")


def universe(min_vol_usd: float = 1e6, max_crypto: int = 150) -> dict:
    """symbol -> (display name, daily offset). Crypto by 24h volume, G10 forex, gold + silver."""
    con = requests.get(f"{BINGX}/openApi/swap/v2/quote/contracts", timeout=20).json()["data"]
    tk = {x["symbol"]: x for x in requests.get(f"{BINGX}/openApi/swap/v2/quote/ticker", timeout=20).json()["data"]}
    out, crypto = {}, []
    for c in con:
        sym = c["symbol"]
        if str(c.get("status")) != "1" or sym not in tk:
            continue
        m = _FX.match(sym)
        if m:
            a, b = m.groups()
            if a in G10 and b in G10:
                out[sym] = (a + b, "-2h")
            continue
        if sym in METALS:
            out[sym] = (METALS[sym], "-2h")
            continue
        if sym.startswith("NC") or not sym.endswith("-USDT"):
            continue  # stocks, indices, energy
        try:
            vol = float(tk[sym].get("quoteVolume") or 0)
        except ValueError:
            vol = 0
        if vol >= min_vol_usd:
            crypto.append((vol, sym))
    for _, sym in sorted(crypto, reverse=True)[:max_crypto]:
        out[sym] = (sym.replace("-USDT", ""), None)
    return out


def _klines_1h(sym: str) -> pd.DataFrame:
    """60 days of 1h candles in ONE request (limit 1440), completed candles only."""
    import time
    r = {}
    for attempt in range(5):  # BingX rate limit answers without 'data': back off and retry
        try:
            r = requests.get(f"{BINGX}/openApi/swap/v3/quote/klines",
                             params=dict(symbol=sym, interval="1h", limit=1440), timeout=20).json()
        except (requests.RequestException, ValueError):
            r = {}
        if r.get("data"):
            break
        time.sleep(1.5 * (attempt + 1))
    else:
        raise RuntimeError(f"no klines: {str(r)[:80]}")
    df = pd.DataFrame(r["data"])
    df.index = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    df = df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()
    return df.iloc[:-1]


def scan_symbol(sym: str, name: str, off: str | None, cutoff: pd.Timestamp, news_times, bear: bool) -> list[dict]:
    from . import strategy as S
    from .backtest import VARIANTS
    from .forward_ptrend_ls import signal as trend_signal
    px = _klines_1h(sym)
    last_close = px.index[-1] + pd.Timedelta("1h")
    hits = []
    # trend: 4h 120-bar breakout (crypto only; FX/metals gross ~0 and funding kills them)
    if off is None:
        h4 = resample(px, "4h")
        h4 = h4[h4.index + pd.Timedelta("4h") <= last_close]
        sig = trend_signal(h4, bear)
        if sig and h4.index[-1] + pd.Timedelta("4h") >= cutoff:
            hits.append(dict(kind="trend", sym=sym, name=name, dir=sig["direction"], entry=sig["close"], stop=sig["stop"],
                             t=h4.index[-1] + pd.Timedelta("4h")))
    seen = set()
    for v in ("D1 CRT, 1h FVG retrace limit entry", "D1 CRT, enter at close",
              "H4 CRT, 1h FVG retrace limit entry", "H4 CRT, enter at close"):
        su = S.build_setups(px, S.Config(daily_offset=off, news_times=news_times, **VARIANTS[v]))
        if su.empty:
            continue
        for s in su[su.entry_time >= cutoff].itertuples():
            k = (v[:2], int(s.direction))
            if k in seen:
                continue
            seen.add(k)
            wk = v[:2] == "D1" and bool(getattr(s, "swept_key_level", False))
            hits.append(dict(kind="crt_wk" if wk else "crt", sym=sym, name=name, dir=int(s.direction), entry=float(s.entry),
                             stop=float(s.stop), t=s.entry_time, tf=v[:2], target=float(s.target),
                             bias=bool(s.bias_aligned), kz=bool(s.killzone)))
    return hits


def _line(h: dict) -> str:
    side = "LONG" if h["dir"] == 1 else "SHORT"
    risk = abs(h["entry"] - h["stop"])
    pct = risk / h["entry"] * 100
    fee = 0.0014 * h["entry"] / risk if risk else 0
    sgt = h["t"].tz_convert("Asia/Singapore").strftime("%H:%M")
    if h["kind"] == "trend":
        what = "4h 120-bar breakout" if h["dir"] == 1 else "4h breakdown (BTC < 200d)"
    else:
        what = f"{h['tf']} CRT" + (" swept last week's level" if h["kind"] == "crt_wk" else "")
        what += f", target {h['target']:.5g}"
        what += (", bias ✅" if h.get("bias") else ", bias ❌") + (", killzone ✅" if h.get("kz") else ", killzone ❌")
    fee_txt = f", fees ~{fee:.2f}R" if fee >= 0.1 else ""
    return f"• {h['name']} {side} {sgt} SGT: {what}. Ref {h['entry']:.5g}, invalidation {h['stop']:.5g} ({pct:.2f}%{fee_txt})"


def run(seen: dict, now: pd.Timestamp | None = None, lookback: str = "4h15min", workers: int = 4) -> list[str]:
    now = now or pd.Timestamp(datetime.now(timezone.utc))
    cutoff = now - pd.Timedelta(lookback)
    from . import news as N
    from .forward_ptrend_ls import btc_bear
    try:
        nt = pd.DatetimeIndex(N.load_history().time.unique())
    except Exception:
        nt = None
    try:
        bear = btc_bear()
    except Exception:
        bear = False
    uni = universe()
    errs = []

    def work(item):
        sym, (name, off) = item
        try:
            return scan_symbol(sym, name, off, cutoff, nt, bear)
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}: {str(e)[:80]}")
            return []

    hits = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(work, uni.items()):
            hits += r
    new = []
    for h in hits:
        k = f"wide|{h['kind']}|{h['sym']}|{h['t']}|{h['dir']}"
        if k not in seen:
            seen[k] = now.isoformat()
            new.append(h)
    for k in [k for k, v in seen.items() if pd.Timestamp(v) < now - pd.Timedelta(days=4)]:
        seen.pop(k)
    print(f"wide scan: {len(uni)} markets, {len(hits)} setups, {len(new)} new, {len(errs)} errors " + "; ".join(errs[:4]))
    if not new:
        return []
    trend_other = [h for h in new if h["kind"] == "trend" and h["sym"] not in U5]  # U5 trend: core run sends A+
    wk = [h for h in new if h["kind"] == "crt_wk"]
    crt = [h for h in new if h["kind"] == "crt"]
    parts = [f"WIDE SCAN {now.tz_convert('Asia/Singapore').strftime('%H:%M')} SGT: {len(uni)} markets checked (coins over $1M daily volume, G10 forex, gold, silver)."]
    if trend_other:
        parts.append("WATCH, 4h breakouts on coins OUTSIDE the proven five. Same rules as the A+ setup, but across 20 coins "
                     "they drew down -63% in the backtest. Not A+:\n" + "\n".join(_line(h) for h in trend_other))
    if wk:
        parts.append("WATCH, daily CRT that swept last week's high/low (+0.25R on BTC/ETH, in-sample, unproven):\n"
                     + "\n".join(_line(h) for h in wk))
    if crt:
        crt.sort(key=lambda h: (not (h.get("bias") and h.get("kz")), h["name"]))
        show = crt[:12]
        more = f"\n…and {len(crt) - len(show)} more." if len(crt) > len(show) else ""
        parts.append("FYI, regular CRT (NO EDGE after fees in testing; shown for your own read, best-confirmed first):\n"
                     + "\n".join(_line(h) for h in show) + more)
    if len(parts) == 1:
        return []
    return ["\n\n".join(parts)]
