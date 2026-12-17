"""Market data: Binance public archive (deep crypto history), BingX public REST (live + forex perps).

All frames are UTC-indexed with columns open, high, low, close, volume.
Only PUBLIC endpoints are used here. Nothing in this module can place orders.
"""
from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "raw"
RAW.mkdir(parents=True, exist_ok=True)

BINANCE = "https://data.binance.vision/data/spot"
BINGX = "https://open-api.bingx.com"

_COLS = ["open", "high", "low", "close", "volume"]


def _ts_to_utc(x: pd.Series) -> pd.DatetimeIndex:
    # Binance switched from ms to us timestamps in 2025 files.
    x = x.astype("int64").to_numpy()
    ms = x.copy()
    ms[x > 10**14] //= 1000
    return pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True))


def _read_binance_zip(content: bytes) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    raw = pd.read_csv(z.open(z.namelist()[0]), header=None)
    if not str(raw.iloc[0, 0]).isdigit():  # some files carry a header row
        raw = raw.iloc[1:]
    df = pd.DataFrame({c: raw[i + 1].astype(float).values for i, c in enumerate(_COLS)})
    # column 9 = taker BUY base volume -> real historical aggressor flow (buys vs sells)
    df["taker_buy"] = raw[9].astype(float).values
    df.index = _ts_to_utc(raw[0])
    return df


def load_binance(symbol: str = "BTCUSDT", interval: str = "1h", start: str = "2020-01",
                 refresh_current_month: bool = True) -> pd.DataFrame:
    """Download (and cache) Binance spot klines from the public archive."""
    cache = RAW / f"binance_{symbol}_{interval}.parquet"
    have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=_COLS)
    now = datetime.now(timezone.utc)
    months = pd.period_range(start, now.strftime("%Y-%m"), freq="M")
    frames = [have]
    sess = requests.Session()
    for p in months:
        is_current = p == months[-1]
        m_start = pd.Timestamp(p.start_time, tz="UTC")
        m_end = pd.Timestamp(p.end_time, tz="UTC")
        if not is_current and len(have) and (have.index >= m_end.floor("D")).any() \
                and (have.index <= m_start + pd.Timedelta("1D")).any():
            continue
        url = f"{BINANCE}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{p}.zip"
        r = sess.get(url, timeout=60)
        if r.status_code == 200:
            frames.append(_read_binance_zip(r.content))
            continue
        # Current (incomplete) month: daily files.
        if is_current or r.status_code == 404:
            for d in pd.date_range(m_start, min(m_end, pd.Timestamp(now)).floor("D"), freq="D"):
                if len(have) and d < have.index.max().floor("D") and not refresh_current_month:
                    continue
                url = f"{BINANCE}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{d:%Y-%m-%d}.zip"
                rd = sess.get(url, timeout=60)
                if rd.status_code == 200:
                    frames.append(_read_binance_zip(rd.content))
    df = pd.concat([f for f in frames if len(f)])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_parquet(cache)
    return df


_BINGX_INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def fetch_bingx(symbol: str = "BTC-USDT", interval: str = "1h", start: str | None = None,
                cache: bool = True, sleep: float = 0.35) -> pd.DataFrame:
    """Paginate BingX perpetual klines (public). Works for crypto and the NCFX*/NCCO* forex/gold perps."""
    path = RAW / f"bingx_{symbol}_{interval}.parquet"
    have = pd.read_parquet(path) if (cache and path.exists()) else pd.DataFrame(columns=_COLS)
    step = _BINGX_INTERVAL_MS[interval]
    if len(have):
        cur = int(have.index.max().timestamp() * 1000) + step
    else:
        cur = int(pd.Timestamp(start or "2025-01-01", tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    rows, sess, empty_streak = [], requests.Session(), 0
    while cur < end:
        win_end = min(cur + step * 1000, end)
        r, last_err = {}, None
        for attempt in range(6):
            try:
                r = sess.get(f"{BINGX}/openApi/swap/v3/quote/klines",
                             params=dict(symbol=symbol, interval=interval, limit=1440,
                                         startTime=cur, endTime=win_end), timeout=30).json()
                if r.get("code") == 0:
                    break
            except (requests.RequestException, ValueError) as e:
                # Transient network / TLS (SSLEOFError) / bad JSON: retry with a fresh session.
                last_err, r = e, {}
                sess = requests.Session()
            time.sleep(2 + attempt * 2)  # documented rate limit -> back off, never hammer
        else:
            if last_err is not None:
                raise last_err
        data = r.get("data") or []
        if data:
            rows.extend(data)
            empty_streak = 0
        else:
            empty_streak += 1
        cur = win_end
        time.sleep(sleep)
    if rows:
        new = pd.DataFrame(rows)
        new.index = pd.to_datetime(new["time"].astype("int64"), unit="ms", utc=True)
        new = new[_COLS].astype(float)
        have = pd.concat([have, new])
    have = have[~have.index.duplicated(keep="last")].sort_index()
    # The last candle is still forming: keep it out of the cache.
    if cache and len(have):
        have.iloc[:-1].to_parquet(path)
    return have


def resample(df: pd.DataFrame, rule: str, offset: str | None = None) -> pd.DataFrame:
    """OHLC resample. offset e.g. '-7h' makes daily candles open at 17:00 NY (forex convention, winter)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if "taker_buy" in df:
        agg["taker_buy"] = "sum"
    # pandas 3 treats 'D' as a calendar (non-tick) freq and ignores offset; use hours instead.
    rule = {"1D": "24h", "D": "24h", "7D": "168h"}.get(rule, rule)
    out = df.resample(rule, offset=offset, origin="epoch", label="left", closed="left").agg(agg)
    return out.dropna(subset=["open"])


def drop_incomplete(htf: pd.DataFrame, ltf: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Remove a trailing higher-timeframe candle that has not closed yet."""
    if not len(htf):
        return htf
    last_open = htf.index[-1]
    if last_open + pd.Timedelta(rule) > ltf.index[-1] + (ltf.index[-1] - ltf.index[-2]):
        return htf.iloc[:-1]
    return htf


def load_funding(symbol: str = "BTCUSDT", start: str = "2020-01") -> pd.Series:
    """Binance USD-M perpetual funding-rate history (public archive). Index = funding time (UTC)."""
    cache = RAW / f"funding_{symbol}.parquet"
    if cache.exists():
        old = pd.read_parquet(cache)["rate"]
        start = (old.index.max() - pd.Timedelta(days=31)).strftime("%Y-%m")
    else:
        old = pd.Series(dtype=float)
    now = datetime.now(timezone.utc)
    frames = [old]
    sess = requests.Session()
    for p in pd.period_range(start, now.strftime("%Y-%m"), freq="M"):
        r = sess.get(f"{BINANCE.replace('/spot', '')}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{p}.zip", timeout=60)
        if r.status_code != 200:
            continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        d = pd.read_csv(z.open(z.namelist()[0]))
        s = pd.Series(d["last_funding_rate"].astype(float).values,
                      index=pd.to_datetime(d["calc_time"].astype("int64"), unit="ms", utc=True))
        frames.append(s)
    out = pd.concat([f for f in frames if len(f)])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.to_frame("rate").to_parquet(cache)
    return out
