"""Calendario e fasi di seduta di Borsa Italiana (Euronext Milan, ETFplus), ora di Roma.

Orari da borsaitaliana.it (Euronext Milan) e directa.it (ETFplus), verificati il 2026-12-02:

- Euronext Milan: asta di apertura 07:30-09:00 (fine casuale entro 09:00:30), continua
  09:00-17:30, asta di chiusura 17:30-17:35 (fine casuale entro 17:35:30), trading at last
  fino alle 17:40.
- ETFplus: pre-apertura fino alle 09:04 circa, continua 09:04-17:30, chiusura come sopra.

- CFD su indice europeo (Saxo Germany 40, EU Stocks 50, Italy 40): quotano circa 01:15-22:00,
  ma qui la fase ``continuous`` coincide con la seduta a contanti del sottostante, 09:00-17:30,
  quando gli spread sono minimi. Fuori da quella finestra la fase e' ``extended``: il validatore
  ammette solo uscite. Orari esatti da confermare con il TradingSchedule di Saxo.

Le fasi d'asta hanno fine casuale: qui si usa il limite piu' prudente (fine piu' tardiva per
l'apertura, inizio esatto per la chiusura). Le aste di volatilita' non sono prevedibili:
arrivano dal datafeed (``PRICE_AUCT``) e il validatore le riceve come stato del titolo.

Chiusure: 1/1, Venerdi' Santo, Lunedi' dell'Angelo, 1/5, 24/12, 25/12, 26/12, 31/12. Altre
chiusure straordinarie si passano con ``extra_closures``. Verificare ogni anno sul
calendario ufficiale di Borsa Italiana.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum
from zoneinfo import ZoneInfo

ROME = ZoneInfo("Europe/Rome")


class Phase(str, Enum):
    CLOSED = "closed"
    OPENING_AUCTION = "opening_auction"
    CONTINUOUS = "continuous"
    CLOSING_AUCTION = "closing_auction"
    TRADING_AT_LAST = "trading_at_last"
    EXTENDED = "extended"          # CFD fuori dalla seduta a contanti del sottostante


@dataclass(frozen=True)
class Session:
    pre_open: dt.time
    continuous_start: dt.time   # primo istante sicuro di continua (dopo la fine casuale dell'asta)
    continuous_end: dt.time
    closing_auction_end: dt.time  # fine casuale piu' tardiva
    tal_end: dt.time


SESSIONS: dict[str, Session] = {
    "MTA": Session(dt.time(7, 30), dt.time(9, 0, 31), dt.time(17, 30), dt.time(17, 35, 31), dt.time(17, 40)),
    "ETF": Session(dt.time(7, 30), dt.time(9, 4, 1), dt.time(17, 30), dt.time(17, 35, 31), dt.time(17, 40)),
}


CFD_INDEX_HOURS = (dt.time(1, 15), dt.time(9, 0), dt.time(17, 30), dt.time(22, 0))


def easter(year: int) -> dt.date:
    """Domenica di Pasqua (algoritmo anonimo gregoriano)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def holidays(year: int) -> dict[dt.date, str]:
    e = easter(year)
    return {
        dt.date(year, 1, 1): "Capodanno",
        e - dt.timedelta(days=2): "Venerdi' Santo",
        e + dt.timedelta(days=1): "Lunedi' dell'Angelo",
        dt.date(year, 5, 1): "Festa del Lavoro",
        dt.date(year, 12, 24): "Vigilia di Natale",
        dt.date(year, 12, 25): "Natale",
        dt.date(year, 12, 26): "Santo Stefano",
        dt.date(year, 12, 31): "San Silvestro",
    }


def to_rome(when: dt.datetime) -> dt.datetime:
    if when.tzinfo is None:
        raise ValueError("serve un datetime con fuso orario")
    return when.astimezone(ROME)


def is_trading_day(day: dt.date, extra_closures: frozenset[dt.date] = frozenset()) -> bool:
    return day.weekday() < 5 and day not in holidays(day.year) and day not in extra_closures


def phase(when: dt.datetime, market: str = "MTA",
          extra_closures: frozenset[dt.date] = frozenset()) -> Phase:
    """Fase di seduta prevista dall'orario (le aste di volatilita' arrivano dal datafeed)."""
    local = to_rome(when)
    if not is_trading_day(local.date(), extra_closures):
        return Phase.CLOSED
    t = local.time()
    if market == "CFD_INDEX":
        start, cash_open, cash_close, end = CFD_INDEX_HOURS
        if cash_open <= t < cash_close:
            return Phase.CONTINUOUS
        if start <= t < end:
            return Phase.EXTENDED
        return Phase.CLOSED
    s = SESSIONS[market]
    if t < s.pre_open:
        return Phase.CLOSED
    if t < s.continuous_start:
        return Phase.OPENING_AUCTION
    if t < s.continuous_end:
        return Phase.CONTINUOUS
    if t < s.closing_auction_end:
        return Phase.CLOSING_AUCTION
    if t < s.tal_end:
        return Phase.TRADING_AT_LAST
    return Phase.CLOSED


def at(day: dt.date, hhmm: str) -> dt.datetime:
    """Istante ``hh:mm`` di ``day`` in ora di Roma."""
    h, m = (int(x) for x in hhmm.split(":"))
    return dt.datetime.combine(day, dt.time(h, m), tzinfo=ROME)
