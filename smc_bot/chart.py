"""Chart images for Telegram alerts (18 Dec 2026): candles + the plan's levels and the setup's marks.

msg = Msg(text); msg.chart = dict(sym=..., tf="15m", entry=..., stop=..., targets=[...], marks=[(time, price, label)],
                                  zone=(lo, hi, label) or None)
notify.send() renders the chart and sends it as a photo before the text. Rendering never breaks an alert.
"""
from __future__ import annotations

import io

import pandas as pd


class Msg(str):
    """A Telegram message string that can carry a chart spec."""
    chart: dict | None = None


def with_chart(text: str, **spec) -> Msg:
    m = Msg(text)
    m.chart = spec
    return m


_TF = {"5m": ("5m", 5, 120), "15m": ("15m", 15, 120), "1h": ("1h", 60, 120), "4h": ("4h", 240, 120)}


def _candles(sym: str, tf: str, n: int) -> pd.DataFrame:
    from .data import fetch_bingx
    interval, minutes, _ = _TF[tf]
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=minutes * (n + 5))).strftime("%Y-%m-%d")
    df = fetch_bingx(sym, interval, start=start, cache=False)
    return df.iloc[-n:]


def render(spec: dict, df: pd.DataFrame | None = None) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tf = spec.get("tf", "15m")
    n = _TF[tf][2]
    df = df if df is not None else _candles(spec["sym"], tf, n)
    x = list(range(len(df)))
    w = 0.6
    fig, ax = plt.subplots(figsize=(9, 5), dpi=110)
    bg, up, dn, fg = "#131722", "#26a69a", "#ef5350", "#d1d4dc"
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    for i, (o, h, l, c) in enumerate(zip(df.open, df.high, df.low, df.close)):
        col = up if c >= o else dn
        ax.vlines(i, l, h, color=col, linewidth=0.8)
        ax.add_patch(plt.Rectangle((i - w / 2, min(o, c)), w, max(abs(c - o), (h - l) * 0.002), color=col))
    xr = len(df) + 8
    if spec.get("zone"):
        lo, hi, lab = spec["zone"]
        ax.axhspan(lo, hi, color="#2962ff", alpha=0.18)
        ax.text(1, hi, f" {lab}", color="#82a9ff", fontsize=8, va="bottom")

    def level(y, col, lab, ls="-"):
        if y is None:
            return
        ax.axhline(y, color=col, linewidth=1.1, linestyle=ls)
        ax.text(xr, y, f"{lab} {y:.5g}", color=col, fontsize=8, va="center", ha="right",
                bbox=dict(facecolor=bg, edgecolor="none", pad=1))

    level(spec.get("entry"), "#f0b90b", "ENTRY")
    level(spec.get("stop"), dn, "STOP")
    for i, t in enumerate(spec.get("targets") or []):
        level(t, up, f"TP{i + 1}", "--")
    idx = df.index
    for t, p, lab in spec.get("marks") or []:
        t = pd.Timestamp(t)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        if t < idx[0] or t > idx[-1] + (idx[-1] - idx[-2]):
            continue
        i = min(int(idx.searchsorted(t)), len(idx) - 1)
        ax.annotate(lab, (i, p), xytext=(0, -18 if "low" in lab.lower() or "SSL" in lab else 14),
                    textcoords="offset points", color=fg, fontsize=8, ha="center",
                    arrowprops=dict(arrowstyle="->", color=fg, lw=0.8))
    ticks = x[:: max(1, len(x) // 6)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([idx[i].tz_convert("Asia/Singapore").strftime("%d %H:%M") for i in ticks], color=fg, fontsize=8)
    ax.tick_params(colors=fg, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#2a2e39")
    ax.grid(color="#2a2e39", linewidth=0.5)
    ax.set_xlim(-1, xr)
    ys = [v for v in [spec.get("entry"), spec.get("stop"), *(spec.get("targets") or [])] if v is not None]
    lo = min([df.low.min(), *ys]); hi = max([df.high.max(), *ys])
    pad = (hi - lo) * 0.05
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(spec.get("title", f"{spec['sym']} {tf}"), color=fg, fontsize=10, loc="left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg)
    plt.close(fig)
    return buf.getvalue()
