"""Pre-release briefing for USD red-folder news on forex pairs.

What it does, before each USD high-impact release in the next N hours:
  1. Lists the events with consensus (forecast) vs previous, in Singapore time.
  2. Lists related earlier data in the same cycle (PPI/CPI before PCE, ADP/claims before NFP, ...).
  3. Shows the price context on BingX forex perps: run-up over 2h and 24h, pre-news 1h range.
  4. Shows what history says the release will do (range in pips, how often the surprise sign
     decided the direction, how much of the move is gone after the first minute).
  5. Gives a direction probability and a TAKE/SKIP verdict for a position placed before the candle.

The verdict is honest, not optimistic. The research (scripts/prenews_study.py, REPORT_PRENEWS.md,
EUR/USD 1-minute data, 675 USD releases 2020-01..2026-01, 519 from 2022 on) found:
  * No pre-release input predicts the post-release direction better than a coin flip
    (consensus vs previous, last surprise, related prior data, 30-day surprise tally, 2h / 24h
    run-up, and a walk-forward logistic model on all of them: 48.9% out of sample).
  * Even knowing the surprise sign in advance only gives ~70% direction at +15m, and on BingX
    (0.05% taker) that crystal ball earns about +0.00% per trade after costs across all events.
  * Entering 1 minute after the release in the surprise direction: ~52% hit, negative after fees.
So the probability printed is 50% and the pre-release verdict is SKIP unless that changes in a
fresh, out-of-sample test. The value here is the information and the risk numbers, not a call.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import news as N

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "data" / "results" / "prenews_family_stats.csv"
SGT = "Asia/Singapore"

FX_PAIRS = {  # BingX perp symbol -> (label, +1 if pair rises when USD rises)
    "NCFXEUR2USD-USDT": ("EUR/USD", -1),
    "NCFXGBP2USD-USDT": ("GBP/USD", -1),
    "NCFXUSD2JPY-USDT": ("USD/JPY", +1),
    "NCCOGOLD2USD-USDT": ("XAU/USD", -1),
}
PIP = {"EUR/USD": 1e-4, "GBP/USD": 1e-4, "USD/JPY": 1e-2, "XAU/USD": 0.1}

# Earlier releases that feed the same story. Value: families to look back for (35 days).
RELATED = {
    "NFP": ["ADP", "Jobless Claims", "ISM Services", "ISM Mfg", "JOLTS"],
    "CPI": ["PPI", "ISM Services", "ISM Mfg"],
    "PPI": ["CPI"],
    "Core PCE": ["CPI", "PPI"],
    "FOMC": ["CPI", "NFP", "Core PCE", "PPI", "Retail Sales"],
    "Retail Sales": ["Jobless Claims", "NFP"],
    "GDP": ["Retail Sales", "ISM Mfg", "ISM Services"],
}
EXTRA_FAMILIES = {"ADP": r"^ADP Non-Farm Employment Change$"}
# Rough BingX round-trip cost for a forex perp position: maker entry 0.02% + taker exit 0.05%
# + ~0.02% news slippage. Change it if your fee tier differs.
BINGX_RT_COST_PCT = 0.09

# Measured pre-release hit rates (2022-2026, +15m direction). Shown so the user can see the evidence.
EVIDENCE = [
    ("Consensus vs previous", 47.2, 453),
    ("Same series' last surprise", 45.6, 456),
    ("Related earlier data (e.g. PPI before CPI)", 51.0, 147),
    ("30-day USD surprise tally (fade)", 50.5, 461),
    ("24h run-up (fade)", 50.3, 507),
    ("2h run-up", 46.9, 493),
    ("Walk-forward model on all of the above", 48.9, 515),
]


def _family(event: str) -> str | None:
    for fam, pat in {**N.FAMILIES, **EXTRA_FAMILIES}.items():
        if pd.Series([event]).str.contains(pat, regex=True).iloc[0]:
            return fam
    return None


def _calendar() -> pd.DataFrame:
    """This week's calendar (all impacts, all currencies) plus the cache of earlier weeks."""
    try:
        N.fetch_week()
    except Exception as e:  # keep going on the cache, but say so
        print(f"[warn] live calendar fetch failed: {e}")
    if not N.LIVE_CACHE.exists():
        return pd.DataFrame(columns=["time", "currency", "impact", "event", "forecast", "previous"])
    c = pd.read_csv(N.LIVE_CACHE)
    c["time"] = pd.to_datetime(c["time"], utc=True)
    return c


def _related(cal: pd.DataFrame, hist: pd.DataFrame, fam: str, t: pd.Timestamp) -> pd.DataFrame:
    fams = RELATED.get(fam, [])
    if not fams:
        return pd.DataFrame()
    lo = t - pd.Timedelta(days=35)
    c = cal[(cal.currency == "USD") & (cal.time < t) & (cal.time >= lo)].copy()
    c["family"] = c.event.map(_family)
    c = c[c.family.isin(fams)]
    h = hist[(hist.time < t) & (hist.time >= lo)]
    h = h[h.family.isin(fams) | h.event.str.contains(EXTRA_FAMILIES["ADP"], regex=True)]
    rows = []
    for _, r in pd.concat([h[["time", "event", "forecast", "previous", "actual"]],
                           c[["time", "event", "forecast", "previous"]]]).drop_duplicates(
            subset=["time", "event"], keep="first").sort_values("time").iterrows():
        act = r.get("actual")
        act = act if isinstance(act, str) and act.strip() else None
        if act is None:
            # The weekly feed has no actuals. Next week's 'previous' of the same series is the print.
            later = cal[(cal.event == r.event) & (cal.time > r.time)].sort_values("time")
            if len(later) and isinstance(later.previous.iloc[0], str):
                act = later.previous.iloc[0] + " (from next 'previous', may include revision)"
        rows.append(dict(time_sgt=r.time.tz_convert(SGT).strftime("%a %d %b %H:%M"), event=r.event,
                         actual=act or "n/a (feed has no actuals)", forecast=r.forecast, previous=r.previous))
    return pd.DataFrame(rows)


def _px_context(t: pd.Timestamp, now: pd.Timestamp) -> list[dict]:
    from .data import fetch_bingx
    out = []
    start = (now - pd.Timedelta(days=4)).strftime("%Y-%m-%d")
    for sym, (label, usd_sign) in FX_PAIRS.items():
        try:
            px = fetch_bingx(sym, "15m", start=start, cache=False)
        except Exception as e:
            out.append(dict(pair=label, error=str(e)))
            continue
        if len(px) < 120:
            continue
        last = px.close.iloc[-1]
        ch = lambda n: (last / px.close.iloc[-1 - n] - 1) * 100
        rng1h = (px.high.iloc[-4:].max() - px.low.iloc[-4:].min()) / PIP[label]
        atr15 = ((px.high - px.low).iloc[-96:].mean()) / PIP[label]
        out.append(dict(pair=label, price=last, chg_2h_pct=ch(8), chg_24h_pct=ch(96),
                        usd_runup_24h=("USD up" if usd_sign * ch(96) > 0 else "USD down"),
                        range_last_1h_pips=rng1h, avg_15m_bar_pips=atr15))
    return out


def _stats() -> pd.DataFrame:
    return pd.read_csv(STATS) if STATS.exists() else pd.DataFrame()


def briefing(hours_ahead: float = 48, now: pd.Timestamp | None = None, with_prices: bool = True) -> str:
    now = now or pd.Timestamp.now(tz="UTC")
    cal = _calendar()
    hist = N.load_history()
    st = _stats().set_index("family") if STATS.exists() else pd.DataFrame()
    up = cal[(cal.currency == "USD") & (cal.impact == "High") & (cal.time >= now - pd.Timedelta("5min"))
             & (cal.time <= now + pd.Timedelta(hours=hours_ahead))].sort_values("time")
    L = [f"PRE-NEWS BRIEFING  (generated {now.tz_convert(SGT):%a %d %b %H:%M} SGT, next {hours_ahead:g}h)", ""]
    if up.empty:
        L.append("No USD red folders in the window. Normal rules apply.")
        return "\n".join(L)
    for t, g in up.groupby("time"):
        fams = [f for f in (g.event.map(_family)) if f]
        fam = next((f for f in ["FOMC", "NFP", "CPI", "Core PCE", "PPI", "Retail Sales", "GDP",
                                "ISM Services", "ISM Mfg", "JOLTS", "Jobless Claims"] if f in fams), None)
        mins = (t - now).total_seconds() / 60
        L.append("=" * 88)
        L.append(f"{t.tz_convert(SGT):%a %d %b %H:%M} SGT  (in {mins/60:.1f}h)   main event: {fam or g.event.iloc[0]}")
        L.append("-" * 88)
        L.append("1) WHAT IS EXPECTED")
        for _, r in g.iterrows():
            f, p = N._num(r.forecast), N._num(r.previous)
            lean = ""
            if pd.notna(f) and pd.notna(p) and f != p:
                lean = "  consensus expects HIGHER than last" if f > p else "  consensus expects LOWER than last"
            L.append(f"   {r.event:38s} forecast {str(r.forecast):>8s}   previous {str(r.previous):>8s}{lean}")
        if fam:
            rel = _related(cal, hist, fam, t)
            L.append("")
            L.append("2) RELATED EARLIER DATA (last 35 days)")
            L.append(rel.to_string(index=False) if len(rel) else "   none on file")
        if with_prices:
            L.append("")
            L.append("3) PRICE CONTEXT (BingX perps, 15m)")
            for p in _px_context(t, now):
                if "error" in p:
                    L.append(f"   {p['pair']}: price fetch failed ({p['error']})")
                    continue
                L.append(f"   {p['pair']:8s} {p['price']:.5g}  2h {p['chg_2h_pct']:+.2f}%  24h {p['chg_24h_pct']:+.2f}%"
                         f" ({p['usd_runup_24h']})  last-1h range {p['range_last_1h_pips']:.0f} pips,"
                         f" normal 15m bar {p['avg_15m_bar_pips']:.0f} pips")
        L.append("")
        L.append("4) WHAT HISTORY SAYS (EUR/USD, 2022-2026)")
        if fam in st.index:
            s = st.loc[fam]
            L.append(f"   {int(s.n)} past releases. Median move first 1 min {s.median_move_1m_pips:.0f} pips, "
                     f"first 15 min {s.median_move_15m_pips:.0f} pips; 60-min range median "
                     f"{s.median_range_60m_pips:.0f}, 1-in-10 > {s.p90_range_60m_pips:.0f} pips.")
            L.append(f"   Printed USD-positive vs consensus {s.usd_positive_surprise_pct:.0f}% of the time, "
                     f"but that did NOT tell you the price direction.")
            L.append(f"   AFTER the number is out: the surprise sign matched the 15-min direction "
                     f"{s.hit_if_surprise_known_15m:.0f}% of the time, but ~{s.median_share_of_15m_move_done_in_1st_min:.0f}% "
                     f"of that move is done inside the first minute;")
            L.append(f"   entering 1 minute late in the surprise direction won only "
                     f"{s.late_entry_1m_hit_15m:.0f}% at +15 min.")
        elif fam == "FOMC":
            L.append("   FOMC: no consensus surprise to measure; 2-3.5x normal range, direction a coin flip.")
        else:
            L.append("   no history for this event family")
        L.append("")
        L.append("5) PREDICTION + VERDICT")
        L.append("   Direction probability for a pre-release position: 50% USD up / 50% USD down.")
        L.append("   Why 50%: every pre-release input tested gave this hit rate on the 15-min direction:")
        for name, hit, n in EVIDENCE:
            L.append(f"      {name:44s} {hit:4.1f}%  (n={n})")
        cost_pips = BINGX_RT_COST_PCT / 100 * 1.10 / 1e-4
        move = st.loc[fam].median_move_15m_pips if fam in st.index else np.nan
        L.append(f"   BingX round trip ~{BINGX_RT_COST_PCT:.2f}% = ~{cost_pips:.0f} EUR/USD pips vs a median "
                 f"15-min move of {move:.0f} pips." if pd.notna(move) else "")
        L.append("   VERDICT: SKIP. Do not open a forex position before this candle.")
        L.append(f"   Open forex trades: close, or move the stop outside the 1-in-10 60-min range, before "
                 f"{(t - pd.Timedelta('15min')).tz_convert(SGT):%H:%M} SGT. No new entries until "
                 f"{(t + pd.Timedelta('15min')).tz_convert(SGT):%H:%M} SGT (spreads, slippage).")
        L.append("")
    L.append("Source: ForexFactory weekly feed (consensus/previous), BingX public prices, research in "
             "REPORT_PRENEWS.md.")
    return "\n".join(L)
