"""Live analysis: daily bias, CRT/SMC confirmation checklist, live order flow, news risk, and a
TAKE/SKIP verdict that is looked up from the backtest, not guessed."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import news as N
from . import orderflow as OF
from . import smc
from . import stats as T
from . import strategy as S
from .backtest import RES, VARIANTS
from .crt import latest_crt_state
from .data import fetch_bingx, resample

# BingX symbol -> (backtest name, daily offset, asset class)
INSTRUMENTS = {
    "BTC-USDT": ("BTC", None, "crypto"),
    "ETH-USDT": ("ETH", None, "crypto"),
    "NCFXEUR2USD-USDT": ("EURUSD", "-2h", "fx"),
    "NCFXGBP2USD-USDT": ("GBPUSD", "-2h", "fx"),
    "NCFXUSD2JPY-USDT": ("USDJPY", "-2h", "fx"),
    "NCCOGOLD2USD-USDT": ("XAUUSD", "-2h", "fx"),
}
LABEL = {
    "crt_close_past_eq": "CRT: sweep candle closed back past the range equilibrium (50%)",
    "swept_key_level": "CRT: sweep took a key level (previous day / week high or low)",
    "crt_key_candle": "CRT: sweep on a 1am/5am/9am New York H4 candle",
    "bias_aligned": "Daily bias agrees (daily BOS/CHoCH direction)",
    "in_pd_zone": "Long in discount / short in premium of the daily dealing range",
    "swept_swing_liquidity": "Swept a confirmed H4 swing (real liquidity, not just a wick)",
    "ltf_structure_shift": "1h CHoCH/BOS in trade direction (market structure shift)",
    "ltf_fvg": "1h FVG formed in trade direction (displacement)",
    "ltf_ifvg": "1h inverse FVG in trade direction",
    "htf_ob_tap": "Sweep tapped a live H4 order block",
    "htf_breaker_tap": "Sweep tapped a live H4 breaker block",
    "trendline_aligned": "On the right side of the H4 trendline",
    "trendline_sweep": "Swept trendline liquidity and closed back",
    "killzone": "Sweep candle in London/NY killzone",
    "news_clear": "No USD red folder from 2h before sweep to the trade's time stop",
}


def _px(symbol: str, days: int = 400) -> pd.DataFrame:
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    px = fetch_bingx(symbol, "1h", start=start)
    return px.iloc[:-1]  # drop the forming candle


def daily_bias(symbol: str, px: pd.DataFrame | None = None) -> dict:
    name, off, _ = INSTRUMENTS.get(symbol, (symbol, None, "crypto"))
    px = _px(symbol) if px is None else px
    d = resample(px, "1D", offset=off)
    d = d[d.index + pd.Timedelta("1D") <= px.index[-1] + pd.Timedelta("1h")]  # closed days only
    w = resample(px, "7D", offset="96h")
    st = smc.structure(d, 2)
    wst = smc.structure(w, 2) if len(w) > 10 else None
    last_ev = st.events[-1] if st.events else None
    price = px.close.iat[-1]
    pdz = smc.premium_discount(price, st.last_low[-1], st.last_high[-1])
    zones = smc.order_and_breaker_blocks(d, st) + smc.fvg_and_ifvg(d)
    alive = smc.zones_alive_at(zones, len(d) - 1)
    near = sorted(alive, key=lambda z: abs((z.top + z.bottom) / 2 - price))[:4]
    trend = int(st.trend[-1])
    wtrend = int(wst.trend[-1]) if wst is not None else 0
    if trend == 0:
        bias = "neutral"
    else:
        bias = "bullish" if trend == 1 else "bearish"
        if np.isfinite(pdz) and ((trend == 1 and pdz > 0.75) or (trend == -1 and pdz < 0.25)):
            bias += " (but price is deep in " + ("premium" if trend == 1 else "discount") + ": wait for a pullback)"
    tl = smc.trendlines(d, 2).iloc[-1]
    return {
        "symbol": symbol, "as_of": str(px.index[-1] + pd.Timedelta("1h")), "price": price,
        "bias": bias, "daily_trend": trend, "weekly_trend": wtrend,
        "last_structure": (f"{last_ev.kind} {'up' if last_ev.direction == 1 else 'down'} through "
                           f"{last_ev.level:.5g} on {d.index[last_ev.idx]:%Y-%m-%d}") if last_ev else None,
        "dealing_range": (st.last_low[-1], st.last_high[-1]),
        "equilibrium": (st.last_low[-1] + st.last_high[-1]) / 2,
        "premium_discount": pdz,
        "pdh_pdl": (d.high.iat[-1], d.low.iat[-1]),
        "pwh_pwl": (w.high.iat[-2], w.low.iat[-2]) if len(w) > 2 else None,
        "daily_trendline_support": tl.support, "daily_trendline_resistance": tl.resistance,
        "nearest_daily_zones": [f"{z.kind} {'bull' if z.direction == 1 else 'bear'} {z.bottom:.5g}-{z.top:.5g}" for z in near],
        "daily_crt": latest_crt_state(d),
    }


def _similar(trades: pd.DataFrame, variant: str, row: pd.Series, name: str, cls: str) -> tuple[pd.DataFrame, str]:
    """Match on variant + the weekly/daily key-level sweep flag. Raw confluence COUNT is not used:
    in the backtest, more confluences did NOT mean better trades (see REPORT.md)."""
    t = trades[(trades.variant == variant) & (trades.swept_key_level == bool(row.swept_key_level))]
    tag = "key-level sweep" if row.swept_key_level else "no key-level sweep"
    for pool, label in ((t[t.instrument == name], name), (t, f"all {cls} instruments")):
        if len(pool) >= 30:
            return pool, f"{label}, same variant, {tag}"
    return t, f"all {cls} instruments, same variant, {tag} (thin)"


def check(symbol: str, variant: str = "D1 CRT, 1h FVG retrace limit entry", with_flow: bool = True) -> dict:
    """Checklist for the most recent setup of a variant, with the historical verdict."""
    name, off, cls = INSTRUMENTS.get(symbol, (symbol, None, "crypto"))
    px = _px(symbol)
    hist = N.load_history()
    kw = VARIANTS[variant]
    fee = 0.0005
    cfg = S.Config(daily_offset=off, news_times=pd.DatetimeIndex(hist.time.unique()), fee_per_side=fee, **kw)
    su = S.build_setups(px, cfg)
    out = {"symbol": symbol, "variant": variant, "bias": daily_bias(symbol, px)}
    if su.empty:
        out["setup"] = None
        return out
    last = su.iloc[-1]
    age_h = (px.index[-1] - last.entry_time).total_seconds() / 3600
    out["setup"] = {
        "direction": "LONG" if last.direction == 1 else "SHORT",
        "sweep_candle": str(last.sweep_bar), "entry_time": str(last.entry_time),
        "hours_since_entry_signal": round(age_h, 1),
        "entry": last.entry, "stop": last.stop, "target": last.target, "rr": round(last.rr, 2),
        "checklist": {LABEL[k]: bool(last[k]) for k in S.CONFLUENCES},
        "score": int(last.score),
        "fresh": age_h <= 2,
    }
    tpath = RES / f"trades_{cls}.parquet"
    if tpath.exists():
        trades = pd.read_parquet(tpath)
        sim, basis = _similar(trades, variant, last, name, cls)
        v = T.verdict(sim)
        out["verdict"] = {**{k: v[k] for k in ("verdict", "why", "n")}, "basis": basis,
                          "win_rate_%": v.get("win_rate_%"), "win_ci_%": v.get("win_ci_%"),
                          "expectancy_R": v.get("avg_R"), "expectancy_ci_R": v.get("avg_R_ci")}
    if with_flow:
        try:
            snap = OF.snapshot(symbol)
            label, notes = OF.flow_read(snap, int(last.direction))
            out["live_flow"] = {"read": label, "notes": notes, "window": snap["window"]}
        except Exception as e:
            out["live_flow"] = {"error": str(e)}
    out["news_next_24h"] = N.upcoming_risk(pd.Timestamp.now(tz="UTC")).to_dict("records")
    return out


def render(res: dict) -> str:
    b = res["bias"]
    L = [f"=== {res['symbol']}  |  {b['as_of']} UTC  |  price {b['price']:.5g}",
         f"DAILY BIAS: {b['bias'].upper()}  (weekly trend {b['weekly_trend']:+d})",
         f"  last structure: {b['last_structure']}",
         f"  dealing range {b['dealing_range'][0]:.5g} - {b['dealing_range'][1]:.5g}, equilibrium {b['equilibrium']:.5g}, "
         f"price at {b['premium_discount']:.0%} ({'premium' if b['premium_discount'] > .5 else 'discount'})",
         f"  PDH/PDL {b['pdh_pdl'][0]:.5g} / {b['pdh_pdl'][1]:.5g}" + (f", PWH/PWL {b['pwh_pwl'][0]:.5g} / {b['pwh_pwl'][1]:.5g}" if b['pwh_pwl'] else ""),
         f"  nearest daily zones: {', '.join(b['nearest_daily_zones']) or 'none'}",
         f"  daily CRT: {b['daily_crt'].get('signal') or 'no signal on last closed day'}"]
    s = res.get("setup")
    L.append(f"\nSETUP ({res['variant']}):")
    if not s:
        L.append("  none")
    else:
        L.append(f"  {s['direction']} entry {s['entry']:.5g}  stop {s['stop']:.5g}  target {s['target']:.5g}  R:R {s['rr']}"
                 f"  [{'FRESH' if s['fresh'] else str(s['hours_since_entry_signal']) + 'h old, likely played out'}]")
        for k, v in s["checklist"].items():
            L.append(f"   [{'x' if v else ' '}] {k}")
    v = res.get("verdict")
    if v:
        L.append(f"\nVERDICT: {v['verdict']}  - {v['why']}")
        if v["n"]:
            L.append(f"  history: n={v['n']} ({v['basis']}), win {v['win_rate_%']:.0f}% "
                     f"[{v['win_ci_%'][0]:.0f}-{v['win_ci_%'][1]:.0f}], expectancy {v['expectancy_R']:+.2f}R "
                     f"[{v['expectancy_ci_R'][0]:+.2f}, {v['expectancy_ci_R'][1]:+.2f}] after fees")
    f = res.get("live_flow")
    if f:
        L.append(f"\nLIVE ORDER FLOW: {f.get('read', f.get('error'))}  {f.get('window', '')}")
        for n in f.get("notes", []):
            L.append(f"  - {n}")
    nw = res.get("news_next_24h") or []
    L.append("\nRED FOLDERS NEXT 24H: " + (", ".join(f"{e.get('event')} {pd.Timestamp(e['time']):%a %H:%M} UTC" for e in nw if 'event' in e) or "none"))
    return "\n".join(L)
