"""Download dei dati storici gratuiti per crypto (Binance public data) e Forex (Dukascopy).

Solo lettura verso Internet, nessuna chiave, nessun conto. Tutto in cache su disco.
- Crypto: https://data.binance.vision, klines mensili (zip CSV) a 30 minuti.
- Forex: https://datafeed.dukascopy.com, candele orarie mensili BID e ASK (bi5 = LZMA).
"""
from __future__ import annotations

import io
import lzma
import os
import struct
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

UA = "Mozilla/5.0 (research backtest)"
TIMEOUT = float(os.environ.get("ALT_TIMEOUT_S", "60"))


def _get(url: str, retries: int = 6) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            last = e
            if e.code == 429:          # limite di richieste: attesa lunga
                time.sleep(30 * (k + 1))
                continue
        except Exception as e:  # rete instabile: riprova
            last = e
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"download fallito: {url}: {last}")


def _cached(path: str, url: str) -> bytes:
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return fh.read()
    raw = _get(url)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(raw)
    return raw


def _months(start: str, end: str):
    return list(pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M"))


# ---------------------------------------------------------------- crypto

def parse_binance_csv(raw_zip: bytes) -> pd.DataFrame:
    if not raw_zip:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as z:
        name = z.namelist()[0]
        df = pd.read_csv(z.open(name), header=None, usecols=range(5))
    if not str(df.iloc[0, 0]).isdigit():   # alcuni file hanno l'intestazione
        df = df.iloc[1:].astype(float)
    df.columns = ["t", "open", "high", "low", "close"]
    t = df.t.astype("int64")
    unit = np.where(t > 10**14, "us", "ms")   # dal 2025 Binance usa i microsecondi
    ms = np.where(unit == "us", t // 1000, t)
    df.index = pd.to_datetime(ms, unit="ms", utc=True)
    return df[["open", "high", "low", "close"]].astype(float)


def load_binance(symbol: str, start: str, end: str, interval: str = "30m",
                 cache: str = "data_cache", workers: int = 8) -> pd.DataFrame:
    months = _months(start, end)

    def one(p):
        url = (f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/"
               f"{symbol}-{interval}-{p.year}-{p.month:02d}.zip")
        path = os.path.join(cache, "binance", symbol, interval, f"{p.year}-{p.month:02d}.zip")
        return parse_binance_csv(_cached(path, url))

    with ThreadPoolExecutor(workers) as ex:
        parts = [d for d in ex.map(one, months) if len(d)]
    if not parts:
        raise RuntimeError(f"nessun dato Binance per {symbol}")
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    print(f"{symbol}: {len(df)} barre {interval}, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}", flush=True)
    return df


# ---------------------------------------------------------------- forex

_REC = struct.Struct(">IIIIIf")   # secondi dall'inizio del periodo, open, close, low, high, volume
FX = {"EURUSD": 1e5, "GBPUSD": 1e5, "AUDUSD": 1e5, "USDJPY": 1e3, "EURGBP": 1e5, "USDCHF": 1e5}


def decode_bi5(raw: bytes, base: pd.Timestamp, divisor: float) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    data = lzma.decompress(raw)
    n = len(data) // _REC.size
    rows = np.frombuffer(data[: n * _REC.size], dtype=">u4").reshape(n, 6)
    o, c, lo, hi = (rows[:, k].astype("float64") / divisor for k in (1, 2, 3, 4))
    idx = base + pd.to_timedelta(rows[:, 0].astype("int64"), unit="s")
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=idx)


def load_dukascopy_hourly(symbol: str, start: str, end: str, cache: str = "data_cache",
                          workers: int = 8) -> pd.DataFrame:
    """Candele orarie medie (BID+ASK)/2, con colonna ``spread`` (ASK-BID in prezzo)."""
    div = FX[symbol]
    jobs = [(p, s) for p in _months(start, end) for s in ("BID", "ASK")]

    def one(job):
        p, side = job
        url = (f"https://datafeed.dukascopy.com/datafeed/{symbol}/{p.year}/{p.month - 1:02d}/"
               f"{side}_candles_hour_1.bi5")
        path = os.path.join(cache, "dukascopy_h", symbol, f"{p.year}-{p.month:02d}_{side}.bi5")
        base = pd.Timestamp(year=p.year, month=p.month, day=1, tz="UTC")
        return job, decode_bi5(_cached(path, url), base, div)

    with ThreadPoolExecutor(workers) as ex:
        res = dict(ex.map(one, jobs))
    bid = pd.concat([res[j] for j in jobs if j[1] == "BID" and len(res[j])]).sort_index()
    ask = pd.concat([res[j] for j in jobs if j[1] == "ASK" and len(res[j])]).sort_index()
    bid, ask = bid.align(ask, join="inner")
    df = (bid + ask) / 2
    df["spread"] = ask.close - bid.close
    # Dukascopy riempie le ore di mercato chiuso con barre piatte: le togliamo
    flat = (df.high == df.low)
    df = df[~flat]
    print(f"{symbol}: {len(df)} barre 1h, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}", flush=True)
    return df


def load_yahoo_fx(symbol: str, range_: str = "730d", interval: str = "60m") -> pd.DataFrame:
    """Barre orarie Yahoo (circa 2 anni), senza spread: alternativa rapida a Dukascopy."""
    import json
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}=X"
           f"?interval={interval}&range={range_}")
    js = json.loads(_get(url))["chart"]["result"][0]
    q = js["indicators"]["quote"][0]
    idx = pd.to_datetime(js["timestamp"], unit="s", utc=True)
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=idx).dropna()
    df = df[(df.index.minute == 0)]
    df["spread"] = float("nan")
    print(f"{symbol}: {len(df)} barre 1h Yahoo, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}", flush=True)
    return df
