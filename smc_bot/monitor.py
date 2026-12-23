"""Local paper-trading monitor: writes data/monitor.html (self-contained, dark, works offline, reloads every 5 min).

Built at the end of every hourly `forward` run, or on demand with `python -m smc_bot monitor`.
Reads only local files (data/paper_ledger.json, data/paper_journal.csv, data/forward_log.txt). No network, so it is
fast and cannot fail because an exchange is down.
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "monitor.html"
START = 1000.0
PHT = timezone(timedelta(hours=8))
STRATS = {
    "m15": dict(name="1H CRT + 15m FVG retrace", sub="4H bias, killzone, TP 25% of range, stop ×1.5, 3h time stop",
                exp_win="82–86%", exp_r="≈0 to +0.06R", exp_note="many small wins, rare bigger losses"),
    "trend": dict(name="20-day breakout", sub="long only, 4×ATR trailing stop, BTC/ETH/SOL/BNB/XRP",
                  exp_win="≈48%", exp_r="≈+1.9R", exp_note="few trades a year, long flat stretches"),
    "gold_london": dict(name="Gold London breakout, 1:3 (paper test)", sub="close outside the Asian range, stop at its other side, out after 24h", exp_win="≈44%", exp_r="≈+0.07R after costs", exp_note="unproven, losing runs up to 14"),
    "rr_break_4h": dict(name="4h breakout, 1:3", sub="long, 3×ATR stop, fixed 1:3", exp_win="≈40%", exp_r="≈+0.57R before fees", exp_note="losing runs up to 8"),
    "rr_break_1d": dict(name="Daily breakout, 1:3", sub="long, 3×ATR stop, fixed 1:3", exp_win="≈44%", exp_r="≈+0.62R before fees", exp_note="losing runs up to 14"),
    "rr_yt_st": dict(name="4h Supertrend + 200 EMA, 1:3", sub="stop 1.5×ATR, fixed 1:3", exp_win="≈32%", exp_r="≈+0.27R before fees", exp_note="losing runs up to 17"),
    "rr_yt_vol": dict(name="3h volatility breakout, 1:3", sub="stop 2×ATR, fixed 1:3", exp_win="≈31%", exp_r="≈+0.22R before fees", exp_note="losing runs up to 21"),
    "rr_yt_zone": dict(name="15m supply/demand zone with 4h trend, 1:3", sub="limit at the zone, stop past it", exp_win="≈31%", exp_r="≈+0.25R before fees, about +0.08R after", exp_note="losing runs up to 17"),
    "rr_crt_d1": dict(name="Daily CRT with 4h trend, 1:3", sub="stop beyond the sweep", exp_win="≈36%", exp_r="≈+0.39R before fees", exp_note="losing runs up to 13"),
    "rr_crt_h4_choch": dict(name="4H CRT + 1h CHoCH with 4h trend, 1:3", sub="stop beyond the sweep", exp_win="≈40%", exp_r="≈+0.37R before fees", exp_note="losing runs up to 7"),
    "rr_crt_h4_fvg": dict(name="4H CRT + 1h FVG with 4h trend, 1:3", sub="limit at the FVG, stop beyond the sweep", exp_win="≈33%", exp_r="≈+0.20R before fees", exp_note="losing runs up to 10"),
}


# ---------- helpers ----------
def _ts(v) -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(v)
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    except Exception:
        return None


def _pht(v, fmt="%b %d %H:%M") -> str:
    t = _ts(v) if not isinstance(v, (pd.Timestamp, datetime)) else v
    return t.astimezone(PHT).strftime(fmt) if t is not None and not pd.isna(t) else "–"


def _num(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    v = float(v)
    return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.4f}" if abs(v) >= 1 else f"{v:.5g}"


def _sgn(v, fmt="{:+,.2f}", suffix="") -> str:
    if v is None or pd.isna(v):
        return '<span class="mut">–</span>'
    cls = "up" if v > 0 else "dn" if v < 0 else "mut"
    return f'<span class="{cls}">{fmt.format(v)}{suffix}</span>'


def _side(d) -> str:
    return '<span class="pill long">LONG</span>' if int(d) == 1 else '<span class="pill short">SHORT</span>'


def _dur(a, b) -> str:
    ta, tb = _ts(a), _ts(b)
    if ta is None or tb is None:
        return "–"
    m = int((tb - ta).total_seconds() // 60)
    return f"{m // 1440}d {m % 1440 // 60}h" if m >= 1440 else f"{m // 60}h {m % 60:02d}m"


def _esc(v) -> str:
    return html.escape(str(v)) if v is not None and not (isinstance(v, float) and pd.isna(v)) else "–"


# ---------- data ----------
def _load():
    lp = DATA / "paper_ledger.json"
    led = json.loads(lp.read_text()) if lp.exists() else {}
    opens, closed = led.get("open", []), led.get("closed", [])
    jp = DATA / "paper_journal.csv"
    if not closed and jp.exists():
        try:
            closed = pd.read_csv(jp).to_dict("records")
        except Exception:
            closed = []
    closed = sorted(closed, key=lambda p: str(p.get("closed", "")))
    bal = float(led.get("balance", START + sum(float(p.get("pnl", 0)) for p in closed)))
    fp = DATA / "forward_log.txt"
    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines() if fp.exists() else []
    return bal, opens, closed, [l for l in lines if l.strip()]


def _health(lines, now):
    if not lines:
        return "STOPPED", "bad", None, "No runs logged yet"
    last = lines[-1]
    try:
        t = datetime.strptime(json.loads(last.split("  | ")[0])["time_utc"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    except Exception:
        return "ERROR", "bad", None, "Last log line could not be read"
    age = (now - t).total_seconds() / 60
    if "error" in last.lower():
        return ("ERROR", "bad", t, f"Last run reported an error ({age:.0f} min ago)") if age < 75 else \
               ("STOPPED", "bad", t, f"No run for {age / 60:.1f} h")
    if age < 75:
        return "RUNNING", "ok", t, f"Last run {age:.0f} min ago"
    if age <= 180:
        return "LATE", "warn", t, f"Last run {age:.0f} min ago (PC asleep or off?)"
    return "STOPPED", "bad", t, f"No run for {age / 60:.1f} h (PC off, asleep, or task disabled)"


def _equity_svg(closed) -> str:
    W, H, PL, PR, PT, PB = 760, 220, 56, 16, 14, 26
    pts = [START]
    for p in closed:
        pts.append(pts[-1] + float(p.get("pnl", 0) or 0))
    lo, hi = min(pts), max(pts)
    pad = max((hi - lo) * 0.15, 5.0)
    lo, hi = lo - pad, hi + pad
    n = max(len(pts) - 1, 1)
    X = lambda i: PL + (W - PL - PR) * i / n
    Y = lambda v: PT + (H - PT - PB) * (hi - v) / (hi - lo)
    grid = ""
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        grid += (f'<line x1="{PL}" x2="{W - PR}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="g"/>'
                 f'<text x="{PL - 8}" y="{Y(v) + 4:.1f}" class="ax" text-anchor="end">${v:,.0f}</text>')
    base = f'<line x1="{PL}" x2="{W - PR}" y1="{Y(START):.1f}" y2="{Y(START):.1f}" class="base"/>'
    if len(pts) == 1:
        body = (f'<line x1="{PL}" x2="{W - PR}" y1="{Y(START):.1f}" y2="{Y(START):.1f}" class="eq"/>'
                f'<text x="{(W + PL) / 2:.0f}" y="{Y(START) - 14:.1f}" class="lbl" text-anchor="middle">'
                f'No closed trades yet. The curve starts at $1,000.</text>')
    else:
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(pts))
        area = path + f" L{X(len(pts) - 1):.1f},{H - PB} L{X(0):.1f},{H - PB} Z"
        col = "var(--up)" if pts[-1] >= START else "var(--dn)"
        dots = "".join(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="2.6" fill="{col}"><title>after trade {i}: ${v:,.2f}</title></circle>'
                       for i, v in enumerate(pts) if i)
        body = (f'<path d="{area}" fill="{col}" opacity=".10"/><path d="{path}" class="eq" style="stroke:{col}"/>{dots}'
                f'<text x="{W - PR}" y="{H - 8}" class="ax" text-anchor="end">trade #{len(pts) - 1}</text>'
                f'<text x="{PL}" y="{H - 8}" class="ax">start</text>')
    return f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Equity curve">{grid}{base}{body}</svg>'


# ---------- page ----------
def build() -> Path:
    now = datetime.now(timezone.utc)
    bal, opens, closed, lines = _load()
    status, tone, last_t, why = _health(lines, now)
    recent = lines[-24:]
    errs = sum("error" in l.lower() for l in recent)

    cl = pd.DataFrame(closed)
    n = len(cl)
    pnl = cl.pnl.astype(float) if n else pd.Series(dtype=float)
    rr = cl.r.astype(float) if n else pd.Series(dtype=float)
    win = 100 * (pnl > 0).mean() if n else None
    avg_r = rr.mean() if n else None
    gw, gl = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    pf = (gw / gl if gl > 0 else (float("inf") if gw > 0 else None)) if n else None
    eq = START + pnl.cumsum() if n else pd.Series([START])
    dd = float((eq.cummax().clip(lower=START) - eq).max()) if n else 0.0
    open_risk = sum(float(p.get("risk_usd", 0) or 0) for p in opens)
    chg = bal - START

    def tile(label, value, sub=""):
        return f'<div class="tile"><div class="tl">{label}</div><div class="tv">{value}</div><div class="ts">{sub}</div></div>'

    pf_txt = "–" if pf is None else ("∞" if pf == float("inf") else f"{pf:.2f}")
    tiles = "".join([
        tile("Paper balance", f"${bal:,.2f}", _sgn(chg, "{:+,.2f} $") + " &nbsp;" + _sgn(100 * chg / START, "{:+.2f}", "%")),
        tile("Closed trades", f"{n}", f"{len(opens)} open now"),
        tile("Win rate", "–" if win is None else f"{win:.0f}%", f"{int((pnl > 0).sum())} W / {int((pnl <= 0).sum())} L" if n else "no trades yet"),
        tile("Average R", "–" if avg_r is None else _sgn(avg_r, "{:+.2f}R"), "after fees"),
        tile("Profit factor", pf_txt, "gross win ÷ gross loss"),
        tile("Max drawdown", f"${dd:,.2f}", "from the equity peak"),
        tile("Open risk", f"${open_risk:,.2f}", f"{100 * open_risk / max(bal, 1):.2f}% of balance"),
    ])

    cards = ""
    for key, meta in STRATS.items():
        g = cl[cl.strategy == key] if n and "strategy" in cl else pd.DataFrame()
        k = len(g)
        live_w = f"{100 * (g.pnl.astype(float) > 0).mean():.0f}%" if k else "–"
        live_r = _sgn(g.r.astype(float).mean(), "{:+.2f}R") if k else "–"
        live_t = _sgn(g.pnl.astype(float).sum(), "{:+,.2f} $") if k else "–"
        op = sum(1 for p in opens if p.get("strategy") == key)
        cards += f"""<div class="card"><div class="ch"><span class="tag">{key}</span> {meta['name']}</div>
<div class="cs">{meta['sub']}</div>
<table class="cmp"><tr><th></th><th>Live (paper)</th><th>Backtest expectation</th></tr>
<tr><td>Trades</td><td>{k} closed · {op} open</td><td class="mut">{meta['exp_note']}</td></tr>
<tr><td>Win rate</td><td>{live_w}</td><td class="mut">{meta['exp_win']}</td></tr>
<tr><td>Avg R</td><td>{live_r}</td><td class="mut">{meta['exp_r']}</td></tr>
<tr><td>Total $</td><td>{live_t}</td><td class="mut">–</td></tr></table></div>"""

    orows = ""
    for p in opens:
        tgt = "trailing" if p.get("target") is None else _num(p.get("target"))
        orows += (f"<tr><td><span class='tag'>{_esc(p.get('strategy'))}</span></td><td>{_esc(p.get('symbol'))}</td>"
                  f"<td>{_side(p.get('direction', 1))}</td><td class='n'>{_num(p.get('entry'))}</td>"
                  f"<td class='n dn'>{_num(p.get('stop'))}</td><td class='n up'>{tgt}</td>"
                  f"<td class='n'>${float(p.get('risk_usd', 0) or 0):,.2f}</td><td>{_pht(p.get('opened'))}</td>"
                  f"<td>{_pht(p.get('expires')) if p.get('expires') else '–'}</td></tr>")
    otable = (f"<table><thead><tr><th>Strategy</th><th>Symbol</th><th>Side</th><th>Entry</th><th>Stop</th><th>Target</th>"
              f"<th>Risk $</th><th>Opened (PHT)</th><th>Expires (PHT)</th></tr></thead><tbody>{orows}</tbody></table>"
              if opens else '<div class="empty">No open positions. The bot waits for a qualifying setup.</div>')

    crows = ""
    kind = {"target": "target", "stop": "stop", "time": "time"}
    for p in reversed(closed):
        ek = str(p.get("exit_kind", "–"))
        r = p.get("r")
        crows += (f"<tr><td><span class='tag'>{_esc(p.get('strategy'))}</span></td><td>{_esc(p.get('symbol'))}</td>"
                  f"<td>{_side(p.get('direction', 1))}</td><td class='n'>{_num(p.get('entry'))}</td>"
                  f"<td class='n'>{_num(p.get('stop'))}</td><td class='n'>{'trailing' if p.get('target') is None or (isinstance(p.get('target'), float) and pd.isna(p.get('target'))) else _num(p.get('target'))}</td>"
                  f"<td class='n'>{_num(p.get('exit'))}</td><td><span class='ek {kind.get(ek, '')}'>{_esc(ek)}</span></td>"
                  f"<td class='n'>{_sgn(float(r) if r is not None else None, '{:+.2f}R')}</td>"
                  f"<td class='n'>{_sgn(float(p.get('pnl', 0) or 0), '{:+,.2f}')}</td>"
                  f"<td>{_pht(p.get('opened'))}</td><td>{_pht(p.get('closed'))}</td><td>{_dur(p.get('opened'), p.get('closed'))}</td></tr>")
    ctable = (f"<table><thead><tr><th>Strategy</th><th>Symbol</th><th>Side</th><th>Entry</th><th>SL</th><th>TP</th><th>Exit</th>"
              f"<th>Exit kind</th><th>R</th><th>P&amp;L $</th><th>Opened (PHT)</th><th>Closed (PHT)</th><th>Duration</th></tr></thead>"
              f"<tbody>{crows}</tbody></table>" if closed else '<div class="empty">No closed trades yet.</div>')

    log = "".join(f'<div class="{"le" if "error" in l.lower() else "ll"}">{html.escape(l)}</div>' for l in reversed(recent)) \
        or '<div class="ll">No runs logged yet.</div>'

    nxt = (last_t + timedelta(hours=1)) if last_t else None
    when = lambda t: f"{t.astimezone(PHT):%b %d, %I:%M %p} PHT <span class='mut'>· {t:%H:%M} UTC</span>" if t else "–"

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="300">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SMC Bot paper monitor</title>
<style>
:root{{--bg:#0b0f17;--panel:#121826;--line:#1f2a3d;--txt:#e6ebf5;--mut:#8a96ad;--up:#22c55e;--dn:#f05252;--warn:#f5a524;--acc:#5b8cff}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--txt);font:14px/1.45 "Segoe UI",system-ui,sans-serif}}
.wrap{{max-width:1280px;margin:0 auto;padding:18px 22px 40px}}
.top{{display:flex;align-items:center;gap:18px;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 18px}}
.brand{{font-weight:700;font-size:17px;letter-spacing:.2px}} .brand small{{display:block;color:var(--mut);font-weight:400;font-size:12px}}
.badge{{display:inline-flex;align-items:center;gap:8px;font-weight:700;padding:6px 12px;border-radius:999px;font-size:13px;letter-spacing:.6px}}
.badge i{{width:9px;height:9px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}}
.ok{{color:var(--up);background:rgba(34,197,94,.12)}} .warn{{color:var(--warn);background:rgba(245,165,36,.12)}} .bad{{color:var(--dn);background:rgba(240,82,82,.12)}}
.meta{{display:flex;gap:22px;flex-wrap:wrap;margin-left:auto;font-size:13px}} .meta div span{{display:block;color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.6px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-top:14px}}
.tile{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}}
.tl{{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.6px}} .tv{{font-size:22px;font-weight:700;margin:3px 0 2px;font-variant-numeric:tabular-nums}} .ts{{font-size:12px;color:var(--mut)}}
h2{{font-size:13px;text-transform:uppercase;letter-spacing:.8px;color:var(--mut);margin:26px 0 10px;font-weight:600}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}}
.chart{{width:100%;height:auto;display:block}} .chart .g{{stroke:var(--line)}} .chart .base{{stroke:var(--mut);stroke-dasharray:4 4;opacity:.6}}
.chart .eq{{fill:none;stroke:var(--acc);stroke-width:2.2}} .chart .ax{{fill:var(--mut);font-size:11px}} .chart .lbl{{fill:var(--txt);font-size:13px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}} .ch{{font-weight:700;font-size:15px}} .cs{{color:var(--mut);font-size:12px;margin:2px 0 10px}}
.tag{{display:inline-block;font:600 11px/1 ui-monospace,Consolas,monospace;padding:4px 7px;border-radius:5px;background:rgba(91,140,255,.15);color:#9db8ff}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}} th{{text-align:left;color:var(--mut);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.5px;padding:8px 10px;border-bottom:1px solid var(--line)}}
td{{padding:8px 10px;border-bottom:1px solid #182133;white-space:nowrap}} tbody tr:hover{{background:#16203200}} tbody tr:hover td{{background:#151d2c}}
.cmp td,.cmp th{{padding:6px 8px}} td.n{{text-align:right}} .scroll{{overflow-x:auto}}
.up{{color:var(--up)}} .dn{{color:var(--dn)}} .mut{{color:var(--mut)}}
.pill{{font-size:11px;font-weight:700;padding:3px 8px;border-radius:5px;letter-spacing:.4px}} .long{{color:var(--up);background:rgba(34,197,94,.13)}} .short{{color:var(--dn);background:rgba(240,82,82,.13)}}
.ek{{font-size:12px;padding:2px 7px;border-radius:5px;background:#1c2536;color:var(--mut)}} .ek.target{{color:var(--up)}} .ek.stop{{color:var(--dn)}} .ek.time{{color:var(--warn)}}
.empty{{color:var(--mut);padding:18px;text-align:center;border:1px dashed var(--line);border-radius:8px}}
.log{{font:12px/1.55 ui-monospace,Consolas,monospace;max-height:340px;overflow:auto}} .ll{{padding:3px 6px;color:#b9c3d6;border-bottom:1px solid #151d2b;white-space:pre-wrap;word-break:break-all}}
.le{{padding:3px 6px;color:#ffb4b4;background:rgba(240,82,82,.09);border-left:3px solid var(--dn);white-space:pre-wrap;word-break:break-all}}
.foot{{margin-top:26px;color:var(--mut);font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}}
</style></head><body><div class="wrap">
<div class="top">
 <div class="brand">SMC Bot · Paper Monitor<small>Paper trading only. No real orders.</small></div>
 <span class="badge {tone}"><i></i>{status}</span><span class="mut" style="font-size:13px">{html.escape(why)}</span>
 <div class="meta">
  <div><span>Last run</span>{when(last_t)}</div>
  <div><span>Next expected</span>{when(nxt)}</div>
  <div><span>Errors (last 24 runs)</span><b class="{'dn' if errs else 'up'}">{errs}</b></div>
 </div>
</div>
<div class="tiles">{tiles}</div>
<h2>Equity curve</h2><div class="panel">{_equity_svg(closed)}</div>
<h2>Strategies: live vs backtest</h2><div class="cards">{cards}</div>
<h2>Open positions ({len(opens)})</h2><div class="panel scroll">{otable}</div>
<h2>Closed trades ({n}), newest first</h2><div class="panel scroll">{ctable}</div>
<h2>Run log (last 24, newest first)</h2><div class="panel log">{log}</div>
<div class="foot"><span>Paper trading only. One week is too few trades to judge edge.</span>
<span>Built {now.astimezone(PHT):%b %d, %I:%M %p} PHT · reloads every 5 min</span></div>
</div></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    return OUT
