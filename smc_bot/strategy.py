"""SMC + CRT setup builder and trade simulator.

A setup = a CRT signal on the setup timeframe (H4 by default) plus a vector of SMC confluences.
Every confluence is computed from data available at the CLOSE of the sweep candle.
Trades are simulated on 1h bars from the next bar's open, with costs, conservative fills
(if stop and target are both inside one 1h bar, the stop is assumed hit first).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import smc
from .crt import crt_signals
from .data import resample

CONFLUENCES = ["crt_close_past_eq", "swept_key_level", "crt_key_candle", "bias_aligned", "in_pd_zone", "swept_swing_liquidity", "ltf_structure_shift",
               "ltf_fvg", "ltf_ifvg", "htf_ob_tap", "htf_breaker_tap", "trendline_aligned",
               "trendline_sweep", "killzone", "news_clear"]


@dataclass
class Config:
    setup_tf: str = "4h"           # CRT candle timeframe
    base_tf: str = "1h"            # execution / confirmation timeframe of the price frame passed in
    bias_tf: str = "1D"            # timeframe whose structure gives the bias ('4h' for M15 trading)
    setup_offset: str | None = None  # '2h' -> H4 candles open 02,06,10,14.. UTC = 1am/5am/9am New York (EST)
    key_candle_hours_utc: tuple = (6, 10, 14)  # GUESS: CRT '1am/5am/9am NY' candles (EST; 1h off in summer)
    fvg_wait_bars: int = 6
    daily_offset: str | None = None  # None = UTC days (crypto). '-2h' = days open 22:00 UTC = 17:00 New York (forex, winter)
    daily_swing_n: int = 2
    setup_swing_n: int = 2
    ltf_swing_n: int = 2
    min_rr: float = 1.0
    entry_model: str = "close"      # 'close' = next open after sweep candle; 'ltf_choch' = wait for 1h structure shift
    choch_wait_bars: int = 6         # 1h bars to wait for the shift before the setup expires
    max_hold_setup_candles: int = 3  # time stop, in setup-TF candles
    fee_per_side: float = 0.0005     # BingX perp taker 0.05% (check your tier)
    slippage_per_side: float = 0.0002
    killzones_utc: tuple = (7, 8, 9, 12, 13, 14)  # GUESS: London open + NY AM, sweep candle START hour
    news_window_h: float = 2.0
    news_times: pd.DatetimeIndex | None = None
    extra: dict = field(default_factory=dict)


def _known_daily_state(daily: pd.DataFrame, st: smc.StructureState, t_close: pd.Timestamp, tf: str = "1D"):
    """Bias-timeframe structure as known at time t (only fully closed candles)."""
    closes = daily.index + pd.Timedelta(tf)
    j = closes.searchsorted(t_close, side="right") - 1
    if j < 0:
        return 0, np.nan, np.nan
    return st.trend[j], st.last_high[j], st.last_low[j]


def _prev_period_hl(per: pd.DataFrame, t: pd.Timestamp):
    """High/low of the last period that CLOSED at or before t (previous day / week)."""
    j = per.index.searchsorted(t, side="right") - 1  # period containing t
    if j - 1 < 0:
        return np.nan, np.nan
    return per.high.iat[j - 1], per.low.iat[j - 1]


def _delta(px: pd.DataFrame, a: int, b: int) -> float:
    if "taker_buy" not in px or b <= a:
        return float("nan")
    v = px.volume.iloc[a:b].sum()
    tb = px.taker_buy.iloc[a:b].sum()
    return float((2 * tb - v) / v) if v > 0 else float("nan")


def build_setups(px1h: pd.DataFrame, cfg: Config, pending: list | None = None) -> pd.DataFrame:
    """pending: if a list is passed, FVG retrace orders still waiting for their fill at the last bar are appended to it."""
    htf = resample(px1h, cfg.setup_tf, offset=cfg.daily_offset if cfg.setup_tf == "1D" else cfg.setup_offset)
    daily = resample(px1h, cfg.bias_tf, offset=cfg.daily_offset if cfg.bias_tf == "1D" else None)
    dst = smc.structure(daily, cfg.daily_swing_n)
    hsw = smc.sweeps(htf, cfg.setup_swing_n, lookback=60)
    lst = smc.structure(px1h, cfg.ltf_swing_n)
    lfvg = smc.fvgs(px1h)
    ltf_ev_idx = pd.DataFrame([(e.idx, e.direction) for e in lst.events], columns=["i", "d"])
    fvg_idx = pd.DataFrame([(g.idx, g.direction) for g in lfvg], columns=["i", "d"])
    fvg_by_key = {(g.idx, g.direction): g for g in lfvg}
    hst = smc.structure(htf, cfg.setup_swing_n)
    hzones = smc.order_and_breaker_blocks(htf, hst)
    tl = smc.trendlines(htf, cfg.setup_swing_n)
    lzones = smc.fvg_and_ifvg(px1h)
    ifvg_idx = pd.DataFrame([(z.active_from, z.direction) for z in lzones if z.kind == "IFVG"], columns=["i", "d"])
    weekly = resample(px1h, "7D", offset="96h")
    daily_hl = daily if cfg.bias_tf == "1D" else resample(px1h, "1D", offset=cfg.daily_offset)  # Monday-open weeks (epoch is a Thursday)
    sig = crt_signals(htf)
    if sig.empty:
        return sig
    tf = pd.Timedelta(cfg.setup_tf)
    rows = []
    news = cfg.news_times if cfg.news_times is not None else pd.DatetimeIndex([], tz="UTC")
    for s in sig.itertuples(index=False):
        t_open, t_close = s.sweep_bar, s.sweep_bar + tf
        i_entry = px1h.index.searchsorted(t_close)
        if i_entry >= len(px1h):
            continue
        d = s.direction
        confirmed = False
        if cfg.entry_model == "ltf_choch":
            w = ltf_ev_idx[(ltf_ev_idx.i >= i_entry) & (ltf_ev_idx.i < i_entry + cfg.choch_wait_bars) & (ltf_ev_idx.d == d)]
            if w.empty:
                continue
            j = int(w.i.iloc[0])
            seg = px1h.iloc[i_entry:j + 1]
            # if stop or target traded before the shift confirmed, the setup is gone
            if (d == 1 and (seg.low.min() <= s.stop or seg.high.max() >= s.target)) or \
               (d == -1 and (seg.high.max() >= s.stop or seg.low.min() <= s.target)):
                continue
            i_entry = j + 1
            if i_entry >= len(px1h):
                continue
            confirmed = True
        limit_fill = False
        if cfg.entry_model == "fvg_retrace":
            # CRT candle-3 entry: wait for a 1h FVG in trade direction after the sweep, then a limit
            # order at the FVG's near edge. Setup dies if stop/target trade first or no fill in time.
            w = fvg_idx[(fvg_idx.i >= i_entry - 1) & (fvg_idx.i < i_entry + cfg.fvg_wait_bars) & (fvg_idx.d == d)]
            if w.empty:
                continue
            g = fvg_by_key[(int(w.i.iloc[0]), d)]
            lvl = g.top if d == 1 else g.bottom
            seg = px1h.iloc[i_entry:g.idx + 1]
            if (d == 1 and (seg.low.min() <= s.stop or seg.high.max() >= s.target)) or \
               (d == -1 and (seg.high.max() >= s.stop or seg.low.min() <= s.target)):
                continue
            fill, ran = None, False
            for jj in range(g.idx + 1, min(g.idx + 1 + cfg.fvg_wait_bars, len(px1h))):
                if (d == 1 and px1h.high.iat[jj] >= s.target) or (d == -1 and px1h.low.iat[jj] <= s.target):
                    ran = True
                    break  # ran to target without us
                if (d == 1 and px1h.low.iat[jj] <= lvl) or (d == -1 and px1h.high.iat[jj] >= lvl):
                    fill = jj
                    break
            if fill is None:
                if pending is not None and not ran and g.idx + 1 + cfg.fvg_wait_bars > len(px1h):
                    step = pd.Timedelta(cfg.base_tf)
                    pending.append(dict(sweep_bar=t_open, direction=d, entry=float(lvl), stop=float(s.stop), target=float(s.target),
                                        armed_time=px1h.index[g.idx] + step,
                                        expires=px1h.index[g.idx] + step * (1 + cfg.fvg_wait_bars)))
                continue
            i_entry, limit_fill, confirmed = fill, True, True
        entry = lvl if limit_fill else px1h.open.iat[i_entry]
        risk = (entry - s.stop) * d
        reward = (s.target - entry) * d
        if risk <= 0 or reward <= 0:
            continue
        rr = reward / risk
        if rr < cfg.min_rr:
            continue
        trend, dh, dl = _known_daily_state(daily, dst, t_close, cfg.bias_tf)
        pdz = smc.premium_discount(entry, dl, dh)
        k = htf.index.get_loc(t_open)
        i0, i1 = px1h.index.searchsorted(t_open), i_entry  # 1h bars inside the sweep candle
        lev = ltf_ev_idx[(ltf_ev_idx.i >= i0) & (ltf_ev_idx.i < i1) & (ltf_ev_idx.d == d)]
        lfv = fvg_idx[(fvg_idx.i >= i0) & (fvg_idx.i < i1) & (fvg_idx.d == d)]
        ext = s.sweep_low if d == 1 else s.sweep_high
        def tapped(kind):
            # the sweep wick traded INTO a live HTF zone of the trade's polarity
            return any(z.active_from < k and (z.bottom <= ext <= z.top or
                       (d == 1 and s.sweep_low <= z.top and s.sweep_close >= z.bottom) or
                       (d == -1 and s.sweep_high >= z.bottom and s.sweep_close <= z.top))
                       for z in smc.zones_alive_at(hzones, k, kind, d))
        lif = ifvg_idx[(ifvg_idx.i >= i0) & (ifvg_idx.i < i1) & (ifvg_idx.d == d)]
        line = tl.support.iat[k] if d == 1 else tl.resistance.iat[k]
        tl_aligned = bool(np.isfinite(line) and ((d == 1 and s.sweep_close > line) or (d == -1 and s.sweep_close < line)))
        tl_sweep = bool(np.isfinite(line) and ((d == 1 and s.sweep_low < line < s.sweep_close)
                                               or (d == -1 and s.sweep_high > line > s.sweep_close)))
        hold_end = t_close + tf * cfg.max_hold_setup_candles
        nw = pd.Timedelta(hours=cfg.news_window_h)
        news_hit = ((news >= t_open - nw) & (news <= hold_end)).any()
        mid = (s.ref_high + s.ref_low) / 2
        pdh, pdl = _prev_period_hl(daily_hl if cfg.setup_tf != "1D" else weekly, t_open)
        rows.append(dict(
            limit_fill=limit_fill,
            crt_close_past_eq=bool((d == 1 and s.sweep_close > mid) or (d == -1 and s.sweep_close < mid)),
            swept_key_level=bool(np.isfinite(pdh) and ((d == -1 and s.sweep_high > pdh >= s.sweep_close)
                                                       or (d == 1 and s.sweep_low < pdl <= s.sweep_close))),
            crt_key_candle=bool(t_open.hour in cfg.key_candle_hours_utc) if cfg.setup_tf != "1D" else False,
            sweep_bar=t_open, entry_time=px1h.index[i_entry], direction=d, entry=entry,
            stop=s.stop, target=s.target, rr=rr,
            ref_range_pct=(s.ref_high - s.ref_low) / entry * 100,
            daily_trend=trend, pd_pos=pdz,
            bias_aligned=bool(trend == d),
            in_pd_zone=bool(np.isfinite(pdz) and ((d == 1 and pdz < 0.5) or (d == -1 and pdz > 0.5))),
            swept_swing_liquidity=bool(hsw.sweep_dir.iat[k] == d),
            ltf_structure_shift=bool(len(lev) > 0) or confirmed,
            ltf_fvg=bool(len(lfv) > 0),
            ltf_ifvg=bool(len(lif) > 0),
            htf_ob_tap=tapped("OB"),
            htf_breaker_tap=tapped("breaker"),
            trendline_aligned=tl_aligned,
            trendline_sweep=tl_sweep,
            killzone=bool(t_open.hour in cfg.killzones_utc),
            news_clear=not bool(news_hit),
            # aggressor flow inside the sweep candle: (taker buys - taker sells) / volume
            sweep_delta=_delta(px1h, i0, px1h.index.searchsorted(t_close)),
        ))
    out = pd.DataFrame(rows)
    if len(out):
        out["score"] = out[CONFLUENCES].sum(axis=1)
    return out


def simulate(setups: pd.DataFrame, px1h: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if setups.empty:
        return setups
    h, l, c = px1h.high.to_numpy(), px1h.low.to_numpy(), px1h.close.to_numpy()
    hold = int(pd.Timedelta(cfg.setup_tf) / pd.Timedelta(cfg.base_tf)) * cfg.max_hold_setup_candles
    cost = 2 * (cfg.fee_per_side + cfg.slippage_per_side)
    res = []
    for s in setups.itertuples(index=False):
        i = px1h.index.get_loc(s.entry_time)
        d, entry, stop, tgt = s.direction, s.entry, s.stop, s.target
        risk = (entry - stop) * d
        outcome, exit_px, bars = "timeout", None, 0
        for j in range(i, min(i + hold, len(px1h))):
            bars = j - i + 1
            hit_stop = l[j] <= stop if d == 1 else h[j] >= stop
            hit_tgt = h[j] >= tgt if d == 1 else l[j] <= tgt
            if hit_stop:   # conservative: stop first if both in one bar
                outcome, exit_px = "loss", stop
                break
            if hit_tgt:
                outcome, exit_px = "win", tgt
                break
        if exit_px is None:
            j = min(i + hold, len(px1h)) - 1
            exit_px = c[j]
        gross_r = (exit_px - entry) * d / risk
        c_trade = cost
        if getattr(s, "limit_fill", False):
            c_trade = cost - cfg.fee_per_side + cfg.extra.get("maker_fee", 0.0002) - cfg.slippage_per_side
        r_mult = gross_r - c_trade * entry / risk
        res.append(dict(outcome=outcome, exit=exit_px, bars_held=bars, gross_r=gross_r, r=r_mult,
                        cost_r=c_trade * entry / risk))
    return pd.concat([setups.reset_index(drop=True), pd.DataFrame(res)], axis=1)


def non_overlapping(trades: pd.DataFrame) -> pd.DataFrame:
    """One position at a time per instrument: what a real account would actually take."""
    keep, busy_until = [], pd.Timestamp.min.tz_localize("UTC")
    for t in trades.sort_values("entry_time").itertuples():
        if t.entry_time >= busy_until:
            keep.append(t.Index)
            busy_until = t.entry_time + pd.Timedelta(hours=int(t.bars_held))  # assumes 1h base bars
    return trades.loc[keep]


def random_baseline(px1h: pd.DataFrame, trades: pd.DataFrame, cfg: Config, seed: int = 7,
                    reps: int = 20) -> pd.DataFrame:
    """Same entry times and same stop/target distances, coin-flip direction.

    If CRT/SMC has edge, real trades must beat this. Without it you cannot tell skill from the
    geometry of the bracket (a 1:2 bracket wins ~1/3 of the time on pure noise).
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        fake = trades[["sweep_bar", "entry_time", "entry", "stop", "target", "direction", "rr"]].copy()
        flip = rng.choice([-1, 1], size=len(fake))
        dist_s = (fake.entry - fake.stop).abs()
        dist_t = (fake.target - fake.entry).abs()
        fake["direction"] = flip
        fake["stop"] = fake.entry - flip * dist_s
        fake["target"] = fake.entry + flip * dist_t
        out.append(simulate(fake, px1h, cfg))
    return pd.concat(out, ignore_index=True)
