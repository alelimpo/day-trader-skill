"""Strategie testate, poche e fissate prima di guardare i dati (per limitare l'overfitting).

Ogni funzione restituisce un DataFrame giornaliero con colonne:
  gross  rendimento lordo del giorno (frazione del nozionale, leva 1)
  turn   nozionale scambiato nel giorno (1 = un lato, 2 = apertura+chiusura)
  held   1 se la posizione e' rimasta aperta oltre la giornata (per il finanziamento overnight)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACK = 60


def _at(df: pd.DataFrame, hhmm: str, col: str = "open") -> pd.Series:
    """Prezzo all'istante hh:mm UTC di ogni giorno (apertura della barra che inizia li')."""
    h, m = map(int, hhmm.split(":"))
    sel = df[(df.index.hour == h) & (df.index.minute == m)][col]
    sel.index = sel.index.normalize()
    return sel[~sel.index.duplicated()]


def _close_at(df, hhmm):  # chiusura della barra che inizia a hh:mm
    return _at(df, hhmm, "close")


def intraday_momentum(df: pd.DataFrame, sig_from: str, sig_to: str, tr_from: str, tr_to_bar: str,
                      filter_k: float = 0.0, prev_day_from: bool = False) -> pd.DataFrame:
    """Segnale = rendimento sig_from -> sig_to; trade nel verso del segnale da tr_from alla chiusura
    della barra che inizia a tr_to_bar. ``prev_day_from``: sig_from e' del giorno prima.
    filtro: solo se |segnale| > k x dev. std. dei 60 giorni precedenti."""
    a = _at(df, sig_from)
    if prev_day_from:
        a = a.shift(1, freq="D")
    b = _at(df, sig_to)
    e = _at(df, tr_from)
    x = _close_at(df, tr_to_bar)
    t = pd.concat({"a": a, "b": b, "e": e, "x": x}, axis=1).dropna()
    sig = t.b / t.a - 1
    pos = np.sign(sig)
    if filter_k > 0:
        sd = sig.rolling(LOOKBACK, min_periods=40).std().shift(1)
        pos = pos.where(sig.abs() > filter_k * sd, 0.0)
    gross = pos * (t.x / t.e - 1)
    return pd.DataFrame({"gross": gross, "turn": 2 * pos.abs(), "held": 0.0})


def daily_trend(close: pd.Series, n: int, long_only: bool = False) -> pd.DataFrame:
    """Posizione di domani = segno(chiusura - media mobile n giorni) di oggi."""
    sma = close.rolling(n).mean()
    sig = np.sign(close - sma)
    if long_only:
        sig = sig.clip(lower=0)
    pos = sig.shift(1).fillna(0)
    ret = close.pct_change().fillna(0)
    gross = pos * ret
    turn = pos.diff().abs().fillna(pos.abs())
    out = pd.DataFrame({"gross": gross, "turn": turn, "held": pos.abs()})
    return out.iloc[n + 1:]


def daily_close(df: pd.DataFrame, hhmm: str) -> pd.Series:
    """Chiusura giornaliera presa all'istante hh:mm UTC."""
    return _at(df, hhmm).dropna()
