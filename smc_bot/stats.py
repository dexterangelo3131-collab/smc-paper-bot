"""Honest trade statistics: confidence intervals, not point estimates."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def boot_ci(x: np.ndarray, reps: int = 2000, seed: int = 1) -> tuple[float, float]:
    if len(x) < 5:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(reps, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def max_drawdown_r(r: np.ndarray) -> float:
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    return float((eq - peak).min()) if len(r) else 0.0


def summarize(tr: pd.DataFrame, label: str = "") -> dict:
    n = len(tr)
    if n == 0:
        return {"label": label, "n": 0}
    r = tr.r.to_numpy()
    wins = int((r > 0).sum())
    lo, hi = wilson(wins, n)
    elo, ehi = boot_ci(r)
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "label": label, "n": n,
        "win_rate_%": 100 * wins / n, "win_ci_%": (100 * lo, 100 * hi),
        "avg_R": float(r.mean()), "avg_R_ci": (elo, ehi),
        "profit_factor": float(gp / gl) if gl > 0 else float("inf"),
        "gross_avg_R": float(tr.gross_r.mean()) if "gross_r" in tr else float("nan"),
        "total_R": float(r.sum()), "max_dd_R": max_drawdown_r(r),
        "avg_rr_planned": float(tr.rr.mean()), "timeout_%": 100 * (tr.outcome == "timeout").mean(),
    }


def fmt(s: dict) -> str:
    if not s.get("n"):
        return f"{s.get('label','')}: no trades"
    return (f"{s['label']}: n={s['n']}, win {s['win_rate_%']:.1f}% "
            f"[{s['win_ci_%'][0]:.1f}-{s['win_ci_%'][1]:.1f}], avg {s['avg_R']:+.3f}R "
            f"[{s['avg_R_ci'][0]:+.3f}, {s['avg_R_ci'][1]:+.3f}] (pre-cost {s['gross_avg_R']:+.3f}R), PF {s['profit_factor']:.2f}, "
            f"total {s['total_R']:+.1f}R, maxDD {s['max_dd_R']:.1f}R")


def verdict(similar: pd.DataFrame, min_n: int = 30) -> dict:
    """TAKE only if the 95% CI of expectancy for historically similar setups is above zero."""
    s = summarize(similar, "similar setups")
    if s["n"] < min_n:
        return {**s, "verdict": "SKIP", "why": f"only {s['n']} similar historical setups (< {min_n}); no evidence either way"}
    lo, hi = s["avg_R_ci"]
    if lo > 0:
        v, why = "TAKE", "expectancy CI entirely above 0R after costs"
    elif hi < 0:
        v, why = "SKIP", "expectancy CI entirely below 0R: historically a losing setup"
    else:
        v, why = "SKIP (no proven edge)", "expectancy CI straddles 0R: indistinguishable from a coin flip after costs"
    return {**s, "verdict": v, "why": why}
