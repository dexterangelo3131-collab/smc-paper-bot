"""Backtest runner: every instrument x setup timeframe x entry model, with baselines and an
in-sample / out-of-sample split. Writes trades to data/results/ (used by the live verdict)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import news as N
from . import stats as T
from . import strategy as S

RES = Path(__file__).resolve().parent.parent / "data" / "results"
RES.mkdir(parents=True, exist_ok=True)

VARIANTS = {
    "H4 CRT, enter at close": dict(setup_tf="4h", entry_model="close", max_hold_setup_candles=3),
    "H4 CRT, wait 1h CHoCH": dict(setup_tf="4h", entry_model="ltf_choch", max_hold_setup_candles=3),
    "H4 CRT (1/5/9am NY candles), wait 1h CHoCH": dict(setup_tf="4h", setup_offset="2h", entry_model="ltf_choch", max_hold_setup_candles=3),
    "H4 CRT, 1h FVG retrace limit entry": dict(setup_tf="4h", entry_model="fvg_retrace", max_hold_setup_candles=3),
    "D1 CRT, enter at close": dict(setup_tf="1D", entry_model="close", max_hold_setup_candles=2),
    "D1 CRT, wait 1h CHoCH": dict(setup_tf="1D", entry_model="ltf_choch", choch_wait_bars=12, max_hold_setup_candles=2),
    "D1 CRT, 1h FVG retrace limit entry": dict(setup_tf="1D", entry_model="fvg_retrace", fvg_wait_bars=12, max_hold_setup_candles=2),
}


def run_instrument(name: str, px1h: pd.DataFrame, fee: float, slip: float, daily_offset=None,
                   oos_start: str = "2024-01-01", baseline_reps: int = 10) -> tuple[list[dict], pd.DataFrame]:
    hist = N.load_history()
    news_times = pd.DatetimeIndex(hist.time.unique())
    rows, all_tr = [], []
    for vname, kw in VARIANTS.items():
        cfg = S.Config(fee_per_side=fee, slippage_per_side=slip, daily_offset=daily_offset,
                       news_times=news_times, **kw)
        su = S.build_setups(px1h, cfg)
        tr = S.simulate(su, px1h, cfg)
        if tr.empty:
            rows.append({"instrument": name, "variant": vname, "n": 0})
            continue
        tr["instrument"], tr["variant"] = name, vname
        all_tr.append(tr)
        base = S.random_baseline(px1h, tr, cfg, reps=baseline_reps)
        oos = pd.Timestamp(oos_start, tz="UTC")
        for label, sub in (("all", tr), ("in-sample", tr[tr.entry_time < oos]),
                           ("out-of-sample", tr[tr.entry_time >= oos]),
                           ("random-direction baseline", base),
                           ("top-third confluence score", tr[tr.score >= tr.score.quantile(0.67)]),
                           ("bias+swing sweep", tr[tr.bias_aligned & tr.swept_swing_liquidity])):
            s = T.summarize(sub, label)
            rows.append({"instrument": name, "variant": vname, **s})
    trades = pd.concat(all_tr, ignore_index=True) if all_tr else pd.DataFrame()
    return rows, trades


def feature_table(trades: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (inst, var), g in trades.groupby(["instrument", "variant"]):
        for k in S.CONFLUENCES:
            a, b = g[g[k]], g[~g[k]]
            sa, sb = T.summarize(a, "with"), T.summarize(b, "without")
            out.append(dict(instrument=inst, variant=var, confluence=k,
                            n_with=sa["n"], avgR_with=sa.get("avg_R"), win_with=sa.get("win_rate_%"),
                            n_without=sb["n"], avgR_without=sb.get("avg_R"), win_without=sb.get("win_rate_%")))
    return pd.DataFrame(out)


def save(rows: list[dict], trades: pd.DataFrame, tag: str):
    pd.DataFrame(rows).to_csv(RES / f"summary_{tag}.csv", index=False)
    trades.to_parquet(RES / f"trades_{tag}.parquet")
    feature_table(trades).to_csv(RES / f"features_{tag}.csv", index=False)
