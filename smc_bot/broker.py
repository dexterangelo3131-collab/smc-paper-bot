"""The broker the user trades on by hand: Exness, on MetaTrader 5 (since 23 Dec 2026; BingX before that).

This file is the one place for what Exness offers, how it sizes orders and what a trade costs. Nothing here connects to
Exness or MT5: Exness has no public price API, and the MetaTrader5 Python package needs Windows and an open terminal, so
it can't run on the hourly GitHub job. Setups are still found on BingX's public prices. An Exness quote can differ a
little, which is why alerts also give the stop and targets as distances from the fill.

Sources (Exness help centre, read 23 Dec 2026): Cryptocurrencies, Standard Cent account, Account type suffixes.
Spreads are averages for a Standard account measured by lowspreadbroker.com in March 2026: BTC $18, ETH $1.20.
They are rounded up here, and they widen at weekends and on news. Swaps are not included: Exness advertises crypto as
swap-free, but that depends on the account.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

NAME = "Exness"
SLIP = 0.0002        # assumed slippage per side on market orders and stops
RISK_USD = 5.0       # the user's own sheet: $5 a trade


@dataclass(frozen=True)
class Market:
    mt5: str                    # symbol in MT5 without the account suffix (Standard adds m, Standard Cent adds c)
    contract: float             # units in 1 lot
    min_lot: float
    spread: float               # round trip, as a fraction of price
    cent_contract: float | None = None  # units in 1 lot on a Standard Cent account, only where Exness states it
    step: float = 0.01


# bot symbol -> what it is on Exness. SOL, BNB, XRP and the other coins are not on Exness's crypto list.
MARKETS = {
    "BTC-USDT": Market("BTCUSD", 1, 0.01, 0.0004, cent_contract=0.01),
    "ETH-USDT": Market("ETHUSD", 1, 0.1, 0.0006),
}
CRYPTO = list(MARKETS)
# Forex and gold are only used by the trade checker (ask.py). Usual MT5 lot sizes; the spreads are guesses, not measured.
# Pairs not quoted in USD are left out, because their risk per lot is not in dollars.
MARKETS |= {"NCCOGOLD2USD-USDT": Market("XAUUSD", 100, 0.01, 0.0002, cent_contract=1)}
MARKETS |= {f"NCFX{c}2USD-USDT": Market(f"{c}USD", 100_000, 0.01, 0.0002, cent_contract=1000) for c in ("EUR", "GBP", "AUD", "NZD")}
_DEFAULT_SPREAD = 0.0010        # anything else: a cautious guess, never used for a tested setup


def side_cost(sym: str, market: bool) -> float:
    """Cost of one side as a fraction of price: half the spread, plus slippage unless it rests as a limit or target."""
    m = MARKETS.get(sym)
    return (m.spread if m else _DEFAULT_SPREAD) / 2 + (SLIP if market else 0.0)


def lots(sym: str, risk_per_unit: float, usd: float = RISK_USD, cent: bool = False) -> float | None:
    """Lots that lose at most `usd` at the stop, rounded DOWN to the lot step. 0.0 = even the smallest order risks more.
    None = unknown market, or no stated cent contract size."""
    m = MARKETS.get(sym)
    contract = m and (m.cent_contract if cent else m.contract)
    if not contract or risk_per_unit <= 0:
        return None
    n = math.floor(usd / (risk_per_unit * contract) / m.step + 1e-9) * m.step
    return round(n, 8) if n >= m.min_lot - 1e-9 else 0.0


def size_line(sym: str, entry: float, stop: float, usd: float = RISK_USD) -> str:
    """The order size to type into MT5, or a warning when the smallest order risks more than the user's limit."""
    m, risk = MARKETS.get(sym), abs(entry - stop)
    if m is None:
        return f"Size: not sized, this market is not set up for {NAME} in the bot"
    n = lots(sym, risk, usd)
    if n:
        return f"Size for ${usd:g} risk: {n:g} lots {m.mt5} (loses ${n * m.contract * risk:.2f} at the stop)"
    out = (f"⚠️ Size: too big for ${usd:g} risk on a normal account. The smallest order, {m.min_lot:g} lots, "
           f"loses ${m.min_lot * m.contract * risk:.2f} at the stop")
    c = lots(sym, risk, usd, cent=True)
    if c:
        out += f". On a Standard Cent account: {c:g} lots {m.mt5}c"
    return out
