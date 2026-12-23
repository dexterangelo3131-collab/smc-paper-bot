"""The setups the bot looks for: fixed 1:2 to 1:3 reward-to-risk only (22 Dec 2026).

Chosen by research/rr_study.py on BTC/ETH/SOL/BNB/XRP, Oct 2019 to Dec 2026, exits checked on 1-minute candles, judged
BEFORE fees at the user's request. To be here a setup needed, at 1:3: +0.20R or more per trade, a 95% range above zero,
a profit in both 2019-23 and 2024-26, and a profit on at least 4 of the 5 coins. Everything else was dropped, including the rule
sheet, plain CRT, the m15 leg and breakdown shorts. See research/REPORT_RR.md.

A setup is only used while it can still be entered at 1:2 to 1:3: if price already ran more than CHASE x risk past the
entry, came back more than half way to the stop, touched the stop or reached 1R, it is dropped. Targets are always
2R and 3R from the price you can get now, so the ratio in the message is the ratio you take.
The paper ledger takes every one of them at 1:3. Paper only: nothing here places orders.

Since 23 Dec 2026 the user trades on Exness (broker.py), which lists only BTC and ETH of the five coins, so only those two
are scanned and the numbers below are for those two, with Exness costs (research/REPORT_EXNESS.md).

Adding a setup: write a find_xxx(sym, h1, h4, state, now) -> list[Signal] and add its tested numbers to EVIDENCE.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import broker as B
from . import paper as P
from .data import fetch_bingx, resample
from .smc import atr

SYMBOLS = B.CRYPTO     # the tested coins that Exness lists
RR_MIN, RR_MAX = 2.0, 3.0
CHASE = 0.25          # max distance past the entry, in R
MAX_ALERTS = 2        # per run: the coins move together, so more alerts are mostly one bet
QUIET = pd.Timedelta("24h")  # no second alert for the same coin and direction inside this window

# kind -> (rank, name, hold limit, [(rr, win %, gross R, fee R)], trades tested, longest losing run at 1:3)
EVIDENCE = {
    "rr_break_1d": (0, "daily 20-day breakout", "90D", [(2, 48, 0.42, 0.01), (3, 44, 0.62, 0.01)], 81, 14),
    "rr_break_4h": (1, "4h 120-bar breakout", "40D", [(2, 46, 0.36, 0.02), (3, 40, 0.57, 0.02)], 180, 8),
    # From YouTube and GitHub (yt_setups.py). Also profitable on 7 coins never used to pick them, so they rank above the CRT setups.
    "rr_yt_st": (2, "4h Supertrend flip with the 200 EMA", "83D", [(2, 41, 0.22, 0.04), (3, 32, 0.27, 0.04)], 246, 16),
    "rr_yt_vol": (3, "3h volatility breakout (all five coins)", "62D", [(2, 38, 0.13, 0.03), (3, 31, 0.22, 0.03)], 1340, 21),
    "rr_yt_zone": (4, "15m supply/demand zone with the 4h trend", "5D", [(2, 39, 0.18, 0.17), (3, 31, 0.25, 0.17)], 596, 17),
    "rr_crt_d1": (5, "daily CRT with the 4h trend", "10D", [(2, 40, 0.19, 0.05), (3, 36, 0.39, 0.05)], 118, 13),
    "rr_crt_h4_choch": (6, "4H CRT + 1h CHoCH with the 4h trend", "3D", [(2, 43, 0.21, 0.06), (3, 40, 0.37, 0.06)], 91, 7),
    "rr_crt_h4_fvg": (7, "4H CRT + 1h FVG retrace with the 4h trend", "3D", [(2, 38, 0.10, 0.07), (3, 33, 0.20, 0.07)], 222, 10),
}
# Tracked on paper, not sent to Telegram: rr_yt_vol was flat in 2026, and rr_crt_h4_choch lost on BTC and ETH in 2024-26
# (-0.20R at 1:3), so it no longer passes the "profit in both periods" rule on the coins that can be traded.
PAPER_ONLY = {"rr_yt_vol", "rr_crt_h4_choch"}


@dataclass
class Signal:
    kind: str
    sym: str
    direction: int
    entry: float
    stop: float
    time: pd.Timestamp          # when the setup became tradable
    ref: pd.Timestamp           # the candle that made it (identifies the setup across runs)
    checks: list                # [(True/False/None, text)] shown in the alert
    limit: bool = False         # resting order not filled yet
    fill_by: pd.Timestamp | None = None
    cancel_px: float | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}|{self.sym}|{self.ref}|{self.direction}"

    def target(self, rr: float) -> float:
        return self.entry + rr * (self.entry - self.stop)


# ------------------------------------------------------------------ detectors (closed candles only)
def find_breakouts(sym: str, h1: pd.DataFrame, h4: pd.DataFrame, state: pd.Series, now: pd.Timestamp,
                   d1: pd.DataFrame | None = None) -> list[Signal]:
    out = []
    for kind, d, n, tf, txt in (("rr_break_4h", h4, 120, "4h", "4h candle CLOSED above the 120-bar high (not a wick)"),
                                ("rr_break_1d", d1, 20, "1D", "daily candle CLOSED above the 20-day high (not a wick)")):
        if d is None or len(d) < n + 21:
            continue
        hh, a = d.high.rolling(n).max().shift(1), atr(d, 20)
        for i in range(len(d) - 6, len(d)):
            c = float(d.close.iloc[i])
            if c > hh.iloc[i]:
                out.append(Signal(kind, sym, 1, c, c - 3 * float(a.iloc[i]), d.index[i] + pd.Timedelta(tf), d.index[i],
                                  [(True, txt), (True, "stop 3 ATR below, outside normal noise")]))
    return out


def find_crt(sym: str, h1: pd.DataFrame, h4: pd.DataFrame, state: pd.Series, now: pd.Timestamp) -> list[Signal]:
    from . import strategy as S
    out, h1 = [], h1.iloc[-40 * 24:]  # 40 days is plenty: only setups from the last day are used
    # Entries at the next candle's open need that candle to exist: add the forming hour as a flat bar at its open.
    stub = pd.DataFrame({k: 0.0 if k == "volume" else float(h1.close.iloc[-1]) for k in h1.columns}, index=[h1.index[-1] + pd.Timedelta("1h")])
    live = pd.concat([h1, stub])

    def state_at(t):
        k = state.index.searchsorted(t, side="right") - 1
        return int(state.iloc[k]) if k >= 0 else 0

    for kind, tf, em in (("rr_crt_d1", "1D", "close"), ("rr_crt_h4_choch", "4h", "ltf_choch"), ("rr_crt_h4_fvg", "4h", "fvg_retrace")):
        pend: list = []
        su = S.build_setups(h1 if em == "fvg_retrace" else live, S.Config(setup_tf=tf, entry_model=em, min_rr=0.0), pend)
        lab = "Daily" if tf == "1D" else "4H"
        confirm = {"ltf_choch": "1h CHoCH after the sweep", "fvg_retrace": "1h FVG formed after the sweep"}.get(em)

        def checks(d):
            c = [(True, f"{lab} candle swept the prior candle's {'low' if d == 1 else 'high'} and closed back inside (CRT)")]
            return c + ([(True, confirm)] if confirm else []) + [(True, f"4h trend is {'up' if d == 1 else 'down'}: trading with it")]

        for s in su.itertuples() if len(su) else ():
            d = int(s.direction)
            if s.entry_time >= now - pd.Timedelta("26h") and state_at(s.entry_time) == d:
                out.append(Signal(kind, sym, d, float(s.entry), float(s.stop), s.entry_time, s.sweep_bar, checks(d)))
        for q in pend:
            d = int(q["direction"])
            if q["expires"] > now and state_at(now) == d:
                out.append(Signal(kind, sym, d, q["entry"], q["stop"], q["armed_time"], q["sweep_bar"], checks(d), limit=True,
                                  fill_by=q["expires"], cancel_px=q["target"]))
    return out


# ------------------------------------------------------------------ is it still a 1:2 to 1:3 trade right now?
def tradable(s: Signal, h1: pd.DataFrame, now: pd.Timestamp) -> Signal | None:
    """The signal repriced to what can be entered now, or None if it is gone. h1 includes the forming candle."""
    d, risk = s.direction, (s.entry - s.stop) * s.direction
    if risk <= 0:
        return None
    since = h1[h1.index >= s.time.floor("1h")]
    px = float(h1.close.iloc[-1])
    if len(since):
        worst = since.low.min() if d == 1 else since.high.max()
        if (worst - s.stop) * d <= 0:
            return None
        later = since.iloc[1:]  # the first hour can hold prices from before a retrace fill
        if not s.limit and len(later) and ((later.high.max() if d == 1 else later.low.min()) - s.entry) * d >= risk:
            return None
    if s.limit:
        return s if (px - s.entry) * d > 0 else None  # already through the level: the next run sees it as filled
    moved = (px - s.entry) * d / risk
    if moved > CHASE or moved < -0.5:
        return None
    return Signal(**{**s.__dict__, "entry": px})


def scan(log: list, since: pd.Timestamp, now: pd.Timestamp | None = None) -> list[Signal]:
    """Find setups that became tradable after `since`, open them on paper at 1:3, and return the newly opened
    ones, best evidence first. A coin already in a trade of the same setup is not a new signal (as tested)."""
    from .forward_ltf import _btc_bear_series, trend_state
    from .yt_setups import find_supertrend, find_volatility, find_zone
    now = now or pd.Timestamp.now(tz="UTC")
    since = max(since, now - pd.Timedelta("24h"))
    bear, found = _btc_bear_series(), []
    for sym in SYMBOLS:
        try:
            raw = fetch_bingx(sym, "1h", start=(now - pd.Timedelta(days=90)).strftime("%Y-%m-%d"), cache=False)
            h1, last = raw.iloc[:-1], raw.index[-1]
            h3, h4, d1 = (resample(h1, tf) for tf in ("3h", "4h", "1D"))
            h3 = h3[h3.index + pd.Timedelta("3h") <= last]
            h4, d1 = h4[h4.index + pd.Timedelta("4h") <= last], d1[d1.index + pd.Timedelta("1D") <= last]
            state = trend_state(sym, bear)
            m15 = fetch_bingx(sym, "15m", start=(now - pd.Timedelta(days=30)).strftime("%Y-%m-%d"), cache=False).iloc[:-1]
            for s in (find_breakouts(sym, h1, h4, state, now, d1) + find_supertrend(sym, h4, now)
                      + find_volatility(sym, h3, now) + find_zone(sym, m15, state, now) + find_crt(sym, h1, h4, state, now)):
                if s.time < since:
                    continue
                live = tradable(s, raw, now)
                if live is not None:
                    found.append(live)
        except Exception as e:  # one coin must not stop the others
            log.append(f"rr {sym} error: {e}")
    found.sort(key=lambda s: (EVIDENCE[s.kind][0], SYMBOLS.index(s.sym)))
    return [s for s in found if _paper(s, now, log) and s.kind not in PAPER_ONLY]


def _paper(s: Signal, now: pd.Timestamp, log: list) -> bool:
    if any(p["strategy"] == s.kind and p["symbol"] == s.sym for p in P._load()["open"]):
        return False  # one open trade per coin and setup, as tested
    hold = pd.Timedelta(EVIDENCE[s.kind][2])
    pos = P.local_open(s.sym, s.direction, s.entry, s.stop, s.target(RR_MAX), opened=now.isoformat(), key=s.key, strategy=s.kind,
                       expires=((s.fill_by if s.limit else now) + hold).isoformat(), fee_entry=B.side_cost(s.sym, market=not s.limit),
                       note=f"{EVIDENCE[s.kind][1]}, 1:3", limit=s.limit, fill_by=s.fill_by.isoformat() if s.limit else None,
                       cancel_px=s.cancel_px)
    if pos:
        log.append(f"OPEN {s.kind} {s.sym} {'LONG' if s.direction == 1 else 'SHORT'} @ {s.entry:.5g}, stop {s.stop:.5g}, "
                   f"target {s.target(RR_MAX):.5g}" + (" (limit)" if s.limit else ""))
    return pos is not None


# ------------------------------------------------------------------ Telegram
def pick(found: list[Signal], sent: dict, now: pd.Timestamp) -> tuple[list[Signal], list[Signal]]:
    """(to send, held back). One per coin and direction, nothing repeated within QUIET, at most MAX_ALERTS a run."""
    for k in [k for k, v in sent.items() if now - pd.Timestamp(v) >= QUIET]:
        sent.pop(k)
    fresh, seen = [], set()
    for s in found:
        k = f"{s.sym}|{s.direction}"
        if k not in sent and k not in seen:
            seen.add(k)
            fresh.append(s)
    return fresh[:MAX_ALERTS], fresh[MAX_ALERTS:]


def card(s: Signal, others: list[Signal] = ()) -> str:
    from . import sniper_models as SM
    from .chart import with_chart
    _, name, hold, table, n, streak = EVIDENCE[s.kind]
    coin, side = s.sym.replace("-USDT", ""), "LONG" if s.direction == 1 else "SHORT"
    f, risk = SM._fmt, abs(s.entry - s.stop)
    sgt = lambda t: t.tz_convert("Asia/Singapore").strftime("%a %H:%M")
    out = [f"{coin} {side}, 1:2 to 1:3", f"Setup: {name}", "",
           (f"Entry: LIMIT {f(s.entry)}, cancel if not filled by {sgt(s.fill_by)} SGT"
            + (f" or if {f(s.cancel_px)} trades first" if s.cancel_px else "")
            if s.limit else f"Entry: around {f(s.entry)} (price now)"),
           f"Stop: {f(s.stop)} ({risk / s.entry * 100:.2f}% away)",
           f"Target 1:2: {f(s.target(2))}", f"Target 1:3: {f(s.target(3))}",
           B.size_line(s.sym, s.entry, s.stop),
           "", f"Prices are BingX's; {B.NAME} on MT5 can differ a little. "
           + (f"Shift all levels by the gap you see, keeping the stop {f(risk)} away" if s.limit else
              f"From your own fill: stop {f(risk)} away, targets {f(2 * risk)} and {f(3 * risk)}"),
           "", "Why it was sent:", *[("✅ " if ok else "❌ ") + t for ok, t in s.checks]]
    try:
        c = SM.context(s.sym, None)
        out += ["", "For your own read:", f"• Structure: daily {SM._trend_word(c['d1'])}, 4H {SM._trend_word(c['h4'])}"]
        if np.isfinite(c["pd"]):
            out.append("• " + SM._range_check(c["pd"], s.direction)[1])
        news = SM._news_near(pd.Timestamp.now(tz="UTC"), 12)
        out.append("• Red folder within 12h: " + "; ".join(news) if news else "• No USD red folder within 12h")
    except Exception as e:
        print(f"rr context skipped: {type(e).__name__}: {e}")
    out += ["", f"Tested {n} times on BTC and ETH since 2020 (at 1:3), before costs:",
            *[f"• 1:{rr}: won {w}%, {g:+.2f}R per trade ({B.NAME} costs about {fee:.2f}R)" for rr, w, g, fee in table],
            f"• Longest losing run at 1:3: {streak} trades"]
    if others:
        out += ["", "Same signal, likely the same bet: " + ", ".join(
            f"{o.sym.replace('-USDT', '')} {'long' if o.direction == 1 else 'short'}" for o in others)]
    return with_chart("\n".join(out), sym=s.sym, tf="4h" if "break" in s.kind or s.kind in ("rr_crt_d1", "rr_yt_st") else "1h", entry=s.entry,
                      stop=s.stop, targets=[s.target(2), s.target(3)], title=f"{coin} {side} - {name}")


def alerts(found: list[Signal], sent: dict, now: pd.Timestamp | None = None) -> list[str]:
    now = now or pd.Timestamp.now(tz="UTC")
    send, held = pick(found, sent, now)
    if not send:
        return []
    from . import sniper_models as SM
    SM._CTX.clear()
    SM.load_news(now)
    msgs = []
    for i, s in enumerate(send):
        same = [o for o in held if o.direction == s.direction] if i == len(send) - 1 else []
        msgs.append(card(s, same))
    for s in send + held:
        sent[f"{s.sym}|{s.direction}"] = now.isoformat()
    return msgs
