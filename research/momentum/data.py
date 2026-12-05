"""Dati intraday gratuiti per il backtest, normalizzati in barre OHLC sull'ora di Berlino.

Fonti:

- **Dukascopy** (``datafeed.dukascopy.com``): candele al minuto BID e ASK dei loro CFD su indice,
  dal 2013 circa, gratis e senza registrazione. Sono i prezzi di un altro broker CFD, non di Saxo
  e non del sottostante: seguono il future anche fuori dalla seduta. Strumenti:
  ``DEUIDXEUR`` (Germany 40), ``EUSIDXEUR`` (Euro Stoxx 50). Niente FTSE MIB.
- **Yahoo Finance** (API ``v8/finance/chart``): indice a contanti. 5 e 30 minuti solo per gli
  ultimi 60 giorni, 60 minuti per gli ultimi 730. ``^GDAXI``, ``^STOXX50E``, ``FTSEMIB.MI``.
- **CSV** locale: colonne ``time,open,high,low,close`` (+ ``spread`` facoltativo), ``time`` in ISO
  8601 con fuso o in UTC.

Ogni loader restituisce un ``DataFrame`` con indice ``DatetimeIndex`` tz-aware (Europe/Berlin)
all'INIZIO della barra, colonne ``open high low close`` (prezzo medio se ci sono bid e ask) e
``spread`` (ask - bid in punti, NaN se ignoto), e l'attributo ``attrs['freq_min']``.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import lzma
import os
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
UA = "Mozilla/5.0 (research backtest)"

DUKASCOPY = {
    # simbolo Dukascopy: (descrizione, divisore del prezzo intero)
    "DEUIDXEUR": ("Germany 40 (CFD Dukascopy)", 1000),
    "EUSIDXEUR": ("Euro Stoxx 50 (CFD Dukascopy)", 1000),
}
# intervallo plausibile del prezzo, per scoprire subito un divisore sbagliato
PLAUSIBLE = {"DEUIDXEUR": (5000, 40000), "EUSIDXEUR": (1500, 9000)}

_REC = struct.Struct(">IIIIIf")    # secondi dall'inizio del giorno UTC, open, close, low, high, volume


def decode_bi5_candles(raw: bytes, day_utc: dt.date, divisor: float) -> pd.DataFrame:
    """Decodifica un file ``*_candles_min_1.bi5`` (LZMA, record big-endian da 24 byte)."""
    if not raw:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    data = lzma.decompress(raw)
    n = len(data) // _REC.size
    rows = np.frombuffer(data[: n * _REC.size], dtype=">u4").reshape(n, 6)
    secs = rows[:, 0].astype("int64")
    o, c, lo, hi = (rows[:, k].astype("float64") / divisor for k in (1, 2, 3, 4))
    base = pd.Timestamp(day_utc, tz="UTC")
    idx = base + pd.to_timedelta(secs, unit="s")
    df = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=idx)
    # Dukascopy riempie i minuti senza scambi con barre piatte: vanno tenute (il prezzo c'e')
    return df


TIMEOUT_S = float(os.environ.get("BACKTEST_TIMEOUT_S", "120"))


def _get(url: str, retries: int = 4) -> bytes:
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            last = e
        except Exception as e:  # rete instabile: riprova con attesa crescente
            last = e
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"download fallito: {url}: {last}")


def _duka_day(symbol: str, side: str, day: dt.date, cache: str) -> bytes:
    path = os.path.join(cache, "dukascopy", symbol, f"{day:%Y}", f"{day:%Y%m%d}_{side}.bi5")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return fh.read()
    url = (f"https://datafeed.dukascopy.com/datafeed/{symbol}/{day.year}/{day.month - 1:02d}/"
           f"{day.day:02d}/{side}_candles_min_1.bi5")
    raw = _get(url)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(raw)
    return raw


def load_dukascopy(symbol: str, start: str, end: str, cache: str = "data_cache",
                   workers: int = 8, progress: bool = True) -> pd.DataFrame:
    """Minuti BID e ASK di ``symbol`` da ``start`` a ``end`` (date incluse, UTC), prezzo medio + spread."""
    if symbol not in DUKASCOPY:
        raise ValueError(f"simbolo Dukascopy non previsto: {symbol}")
    _, divisor = DUKASCOPY[symbol]
    from bridge.market.calendar import is_trading_day
    days = [d.date() for d in pd.bdate_range(start, end) if is_trading_day(d.date())]
    jobs = [(d, s) for d in days for s in ("BID", "ASK")]
    out = {}
    failed = []

    def one(job):
        d, s = job
        try:
            return job, _duka_day(symbol, s, d, cache)
        except RuntimeError as e:   # un giorno che non scende non deve fermare anni di download
            failed.append((d, s, str(e)))
            return job, b""

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for (d, s), raw in ex.map(one, jobs):
            out[(d, s)] = raw
            done += 1
            if progress and (done % 100 == 0 or done == len(jobs)):
                print(f"  {symbol}: {done}/{len(jobs)} file", flush=True)
    if len(failed) > 0.02 * len(jobs):
        raise RuntimeError(f"{symbol}: {len(failed)} file su {len(jobs)} non scaricati, es. {failed[0][2]}")
    if failed:
        print(f"  {symbol}: {len(failed)} file non scaricati, giorni saltati: "
              f"{sorted({str(d) for d, _, _ in failed})[:10]}", flush=True)
    frames = []
    for d in days:
        bid = decode_bi5_candles(out[(d, "BID")], d, divisor)
        ask = decode_bi5_candles(out[(d, "ASK")], d, divisor)
        if bid.empty or ask.empty:
            continue
        j = bid.join(ask, lsuffix="_b", rsuffix="_a", how="inner")
        frames.append(pd.DataFrame({
            "open": (j.open_b + j.open_a) / 2, "high": (j.high_b + j.high_a) / 2,
            "low": (j.low_b + j.low_a) / 2, "close": (j.close_b + j.close_a) / 2,
            "spread": j.close_a - j.close_b,
        }))
    if not frames:
        raise RuntimeError(f"nessun dato Dukascopy per {symbol} tra {start} e {end}")
    df = pd.concat(frames).sort_index()
    df.index = df.index.tz_convert(TZ)
    lo, hi = PLAUSIBLE[symbol]
    med = float(df.close.median())
    if not lo <= med <= hi:
        raise RuntimeError(f"{symbol}: prezzo mediano {med} fuori da {lo}-{hi}, divisore {divisor} sbagliato?")
    df.attrs.update(freq_min=1, source=f"Dukascopy {symbol} (CFD, minuti, bid/ask)", missing_files=len(failed))
    return df


def load_yahoo(ticker: str, interval: str = "5m", range_: str = "60d",
               cache: Optional[str] = "data_cache") -> pd.DataFrame:
    """Barre Yahoo Finance dell'indice a contanti (nessuno spread: colonna NaN)."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(ticker)}"
           f"?interval={interval}&range={range_}&includePrePost=false")
    raw = _get(url)
    if cache:
        p = os.path.join(cache, "yahoo", f"{ticker}_{interval}_{range_}_{dt.date.today():%Y%m%d}.json")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(raw)
    return parse_yahoo(raw, interval)


def parse_yahoo(raw: bytes, interval: str) -> pd.DataFrame:
    res = json.loads(raw)["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(TZ)
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=idx, dtype="float64")
    df = df.dropna(subset=["open", "close"])
    df["spread"] = np.nan
    unit = interval[-1]
    n = int(interval[:-1])
    df.attrs.update(freq_min=n * (60 if unit == "h" else 1),
                    source=f"Yahoo Finance {res['meta'].get('symbol')} {interval}")
    return df


def load_csv(path: str, freq_min: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    t = pd.to_datetime(df.pop("time"), utc=True)
    df.index = pd.DatetimeIndex(t).tz_convert(TZ)
    if "spread" not in df:
        df["spread"] = np.nan
    df = df[["open", "high", "low", "close", "spread"]].astype("float64").sort_index()
    df.attrs.update(freq_min=freq_min, source=f"CSV {os.path.basename(path)}")
    return df


def resample(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggrega in barre da ``minutes`` minuti allineate all'ora (09:00, 09:30, ...)."""
    if minutes == df.attrs.get("freq_min"):
        return df
    agg = df.resample(f"{minutes}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "spread": "median"})
    agg = agg.dropna(subset=["open"])
    agg.attrs = dict(df.attrs, freq_min=minutes)
    return agg


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    out = df.copy()
    out.index = out.index.tz_convert("UTC")
    out.index.name = "time"
    out.to_csv(buf)
    return buf.getvalue().encode()
