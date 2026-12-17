"""Red-folder (high-impact) news: live weekly calendar + historical reaction statistics.

Sources
- Live: ForexFactory's public weekly JSON export (nfs.faireconomy.media/ff_calendar_thisweek.json).
  Each run appends the week to data/calendar/ff_live_cache.csv so history keeps growing.
- History: data/calendar/ff_high_impact_2020_2026.csv, the high-impact events file published in
  github.com/ehsanrs2/forexfactory-scraper (GPL-3.0), 2020-01 .. 2026-01, UTC timestamps.
  KNOWN GAP: Feb 2026 onward is only what the live cache has collected. Not every release is in
  the file (e.g. 65 of ~72 CPI prints), so counts are slightly understated.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CAL_DIR = Path(__file__).resolve().parent.parent / "data" / "calendar"
CAL_DIR.mkdir(parents=True, exist_ok=True)
HIST = CAL_DIR / "ff_high_impact_2020_2026.csv"
LIVE_CACHE = CAL_DIR / "ff_live_cache.csv"
WEEK_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

# Event families we report on. Regex on the ForexFactory title, USD only.
FAMILIES = {
    "CPI": r"^(?:Core )?CPI m/m$|^CPI y/y$",
    "PPI": r"^(?:Core )?PPI m/m$",
    "NFP": r"^Non-Farm Employment Change$",
    "FOMC": r"^Federal Funds Rate$|^FOMC Statement$",
    "FOMC Presser": r"^FOMC Press Conference$",
    "FOMC Minutes": r"^FOMC Meeting Minutes$",
    "Core PCE": r"^Core PCE Price Index m/m$",
    "Retail Sales": r"^(?:Core )?Retail Sales m/m$",
    "ISM Mfg": r"^ISM Manufacturing PMI$",
    "ISM Services": r"^ISM Services PMI$",
    "GDP": r"GDP q/q$",
    "Jobless Claims": r"^Unemployment Claims$",
    "JOLTS": r"^JOLTS Job Openings$",
    "Powell": r"^Fed Chair Powell (?:Speaks|Testifies)$",
}


def _num(x) -> float:
    if not isinstance(x, str) or not x.strip():
        return np.nan
    s = x.strip().replace(",", "")
    mult = 1.0
    if s.endswith("K"):
        mult, s = 1e3, s[:-1]
    elif s.endswith("M"):
        mult, s = 1e6, s[:-1]
    elif s.endswith("B"):
        mult, s = 1e9, s[:-1]
    s = s.rstrip("%")
    try:
        return float(s) * mult
    except ValueError:
        return np.nan


def fetch_week() -> pd.DataFrame:
    """This week's calendar (all impacts). Also appended to the local cache."""
    r = requests.get(WEEK_URL, timeout=20)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df["time"] = pd.to_datetime(df["date"], utc=True)
    df = df.rename(columns={"title": "event", "country": "currency"})
    df = df[["time", "currency", "impact", "event", "forecast", "previous"]]
    old = pd.read_csv(LIVE_CACHE, parse_dates=["time"]) if LIVE_CACHE.exists() else df.iloc[:0]
    allc = pd.concat([old, df]).drop_duplicates(subset=["time", "currency", "event"], keep="last")
    allc.to_csv(LIVE_CACHE, index=False)
    return df


def red_folders_this_week(currencies=("USD",)) -> pd.DataFrame:
    w = fetch_week()
    return w[(w.impact == "High") & (w.currency.isin(currencies))].sort_values("time")


def load_history(currencies=("USD",)) -> pd.DataFrame:
    h = pd.read_csv(HIST)
    h = h.rename(columns={"DateTime": "time", "Currency": "currency", "Event": "event",
                          "Actual": "actual", "Forecast": "forecast", "Previous": "previous"})
    h["time"] = pd.to_datetime(h["time"], utc=True)
    h = h[["time", "currency", "event", "actual", "forecast", "previous"]]
    if LIVE_CACHE.exists():
        lc = pd.read_csv(LIVE_CACHE)
        lc["time"] = pd.to_datetime(lc["time"], utc=True)
        lc = lc[lc.impact == "High"].drop(columns=["impact"])
        lc["actual"] = np.nan
        h = pd.concat([h, lc[lc.time > h.time.max()]])
    h = h[h.currency.isin(currencies)].copy()
    h["family"] = None
    for fam, pat in FAMILIES.items():
        m = h.event.str.contains(pat, regex=True) & h.family.isna()
        h.loc[m, "family"] = fam
    for col in ("actual", "forecast", "previous"):
        h[col + "_n"] = h[col].map(_num) if col in h else np.nan
    return h.sort_values("time").reset_index(drop=True)


def release_times(hist: pd.DataFrame, family: str) -> pd.DataFrame:
    """One row per release time (CPI m/m + core + y/y collapse into one timestamp).

    Surprise is taken from the headline line of the family (first listed with actual & forecast).
    For inflation prints, positive surprise = hotter than forecast (USD-bullish, risk-bearish).
    """
    f = hist[hist.family == family]
    rows = []
    for t, g in f.groupby("time"):
        g2 = g.dropna(subset=["actual_n", "forecast_n"])
        pref = g2[~g2.event.str.startswith("Core")] if len(g2) else g2
        pick = pref.iloc[0] if len(pref) else (g2.iloc[0] if len(g2) else None)
        surprise = (pick.actual_n - pick.forecast_n) if pick is not None else np.nan
        if family == "Jobless Claims":
            surprise = -surprise  # fewer claims = stronger USD
        rows.append(dict(time=t, events=", ".join(sorted(g.event.unique())), surprise=surprise))
    return pd.DataFrame(rows)


def reaction_stats(px15: pd.DataFrame, times: pd.Series, atr_bars: int | None = None) -> pd.DataFrame:
    """Per-release reaction on 15-minute bars.

    Measures (all in % of price, plus 'x normal' = vs the average 15m-bar range of the prior day):
      pre_2h       : move from 2h before release to release
      r15/r60/r240 : high-low range of the first 15 / 60 / 240 minutes after release
      dir60/dir240 : sign of close-to-close move at +60m / +240m
      reversal     : first-15m direction opposite to the +4h direction
      t_extreme    : minutes until the 4h extreme (max |excursion|) printed
      mfe_up/mfe_dn: max excursion up / down within 4h
    """
    idx = px15.index
    bar_min = int((idx[1:] - idx[:-1]).to_series().mode().iloc[0].total_seconds() // 60)
    nb = lambda minutes: max(1, minutes // bar_min)
    atr_bars = atr_bars or nb(24 * 60)
    hi, lo, cl, op = (px15[c].to_numpy() for c in ("high", "low", "close", "open"))
    rng = (px15.high - px15.low).rolling(atr_bars).mean().to_numpy()
    out = []
    for t in times:
        i = idx.searchsorted(t)  # first bar starting at/after release
        if i >= len(idx) or abs((idx[i] - t).total_seconds()) > bar_min * 60 or i < atr_bars + 8 or i + nb(240) >= len(idx):
            continue
        if idx[i] != t:   # release falls inside a bar (e.g. 13:30 on 1h bars): start from that bar
            i = max(0, i - 1) if idx[i] > t else i
        p0 = op[i]
        pre = (p0 / cl[i - nb(120) - 1] - 1) * 100
        win = lambda n: slice(i, i + n)
        r = {}
        for name, n in (("r15", nb(15)), ("r60", nb(60)), ("r240", nb(240))):
            r[name] = (hi[win(n)].max() - lo[win(n)].min()) / p0 * 100
        r["r15_x_normal"] = (hi[i] - lo[i]) / rng[i - 1]
        d15 = np.sign(cl[i] - p0)
        a, b = i + nb(60) - 1, i + nb(240) - 1
        r["dir60"] = int(np.sign(cl[a] - p0))
        r["dir240"] = int(np.sign(cl[b] - p0))
        r["chg60"] = (cl[a] / p0 - 1) * 100
        r["chg240"] = (cl[b] / p0 - 1) * 100
        r["reversal"] = bool(d15 != 0 and r["dir240"] != 0 and d15 != r["dir240"])
        up = hi[win(nb(240))] / p0 - 1
        dn = lo[win(nb(240))] / p0 - 1
        r["mfe_up"], r["mfe_dn"] = up.max() * 100, dn.min() * 100
        ext = np.where(np.abs(up) > np.abs(dn), np.abs(up), np.abs(dn))
        r["t_extreme_min"] = int((np.argmax(ext) + 1) * bar_min)
        r["bar_min"] = bar_min
        out.append(dict(time=t, pre_2h=pre, **r))
    return pd.DataFrame(out)


def summarize_family(px15: pd.DataFrame, hist: pd.DataFrame, family: str) -> dict:
    rel = release_times(hist, family)
    if rel.empty:
        return {"family": family, "n": 0}
    st = reaction_stats(px15, rel.time)
    if st.empty:
        return {"family": family, "n": 0}
    st = st.merge(rel, on="time", how="left")
    s = {
        "family": family, "n": len(st),
        "median_range_15m_%": st.r15.median(), "median_range_1h_%": st.r60.median(),
        "median_range_4h_%": st.r240.median(), "median_15m_vs_normal_x": st.r15_x_normal.median(),
        "p90_range_1h_%": st.r60.quantile(0.9),
        "pct_up_at_4h": (st.dir240 > 0).mean() * 100,
        "pct_first15_reversed_by_4h": st.reversal.mean() * 100,
        "median_min_to_4h_extreme": st.t_extreme_min.median(),
    }
    sv = st.dropna(subset=["surprise"])
    sv = sv[sv.surprise != 0]
    if len(sv) >= 8:
        agree = (np.sign(sv.surprise) == -np.sign(sv.chg60))  # hot USD data -> asset down vs USD
        s["n_with_surprise"] = len(sv)
        s["pct_hot_print_->_asset_down_1h"] = agree.mean() * 100
    return s


def upcoming_risk(now: pd.Timestamp, hours_ahead: float = 24, currencies=("USD",)) -> pd.DataFrame:
    try:
        w = red_folders_this_week(currencies)
    except Exception as e:  # network or format change: fail loud, not silent
        return pd.DataFrame([{"error": f"calendar fetch failed: {e}"}])
    return w[(w.time >= now - pd.Timedelta("1h")) & (w.time <= now + pd.Timedelta(hours=hours_ahead))]
