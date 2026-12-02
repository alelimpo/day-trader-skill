"""Tick size MiFID II (Regolamento delegato UE 2017/588, allegato).

Il tick dipende da due cose:

- la fascia di liquidita' dello strumento, cioe' il numero medio giornaliero di
  contratti (ADNT) sul mercato piu' rilevante, pubblicato ogni anno dall'autorita'
  competente (in vigore dal 1 aprile);
- il prezzo dell'ordine.

Gli ETF azionari usano sempre la fascia piu' liquida (art. 2, par. 3-4).

Tutti i calcoli sono in ``Decimal`` per non avere errori di arrotondamento binario.
"""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

#: Limiti inferiori delle 6 fasce di liquidita' (ADNT). Fascia 1 = meno liquida.
ADNT_BANDS: tuple[int, ...] = (0, 10, 80, 600, 2000, 9000)

#: (prezzo minimo della riga, tick per fascia 1..6). Fonte: allegato del Reg. 2017/588.
_TABLE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("0",     ("0.0005", "0.0002", "0.0001", "0.0001", "0.0001", "0.0001")),
    ("0.1",   ("0.001",  "0.0005", "0.0002", "0.0001", "0.0001", "0.0001")),
    ("0.2",   ("0.002",  "0.001",  "0.0005", "0.0002", "0.0001", "0.0001")),
    ("0.5",   ("0.005",  "0.002",  "0.001",  "0.0005", "0.0002", "0.0001")),
    ("1",     ("0.01",   "0.005",  "0.002",  "0.001",  "0.0005", "0.0002")),
    ("2",     ("0.02",   "0.01",   "0.005",  "0.002",  "0.001",  "0.0005")),
    ("5",     ("0.05",   "0.02",   "0.01",   "0.005",  "0.002",  "0.001")),
    ("10",    ("0.1",    "0.05",   "0.02",   "0.01",   "0.005",  "0.002")),
    ("20",    ("0.2",    "0.1",    "0.05",   "0.02",   "0.01",   "0.005")),
    ("50",    ("0.5",    "0.2",    "0.1",    "0.05",   "0.02",   "0.01")),
    ("100",   ("1",      "0.5",    "0.2",    "0.1",    "0.05",   "0.02")),
    ("200",   ("2",      "1",      "0.5",    "0.2",    "0.1",    "0.05")),
    ("500",   ("5",      "2",      "1",      "0.5",    "0.2",    "0.1")),
    ("1000",  ("10",     "5",      "2",      "1",      "0.5",    "0.2")),
    ("2000",  ("20",     "10",     "5",      "2",      "1",      "0.5")),
    ("5000",  ("50",     "20",     "10",     "5",      "2",      "1")),
    ("10000", ("100",    "50",     "20",     "10",     "5",      "2")),
    ("20000", ("200",    "100",    "50",     "20",     "10",     "5")),
    ("50000", ("500",    "200",    "100",    "50",     "20",     "10")),
)
TABLE: tuple[tuple[Decimal, tuple[Decimal, ...]], ...] = tuple(
    (Decimal(lo), tuple(Decimal(t) for t in ticks)) for lo, ticks in _TABLE
)

ETF_BAND = 6


class TickSizeError(ValueError):
    pass


def D(x) -> Decimal:
    """Converte in Decimal passando da str, cosi' 14.236 resta 14.236."""
    if isinstance(x, Decimal):
        return x
    if isinstance(x, float):
        return Decimal(repr(x))
    return Decimal(str(x))


def band_for_adnt(adnt: float) -> int:
    """Fascia 1..6 dato il numero medio giornaliero di contratti."""
    if adnt < 0:
        raise TickSizeError("ADNT negativo")
    band = 1
    for i, lo in enumerate(ADNT_BANDS, start=1):
        if adnt >= lo:
            band = i
    return band


def tick_size(price, band: int) -> Decimal:
    """Tick valido per un ordine al prezzo ``price`` per uno strumento in fascia ``band``."""
    p = D(price)
    if p <= 0:
        raise TickSizeError(f"prezzo non positivo: {price}")
    if band not in range(1, 7):
        raise TickSizeError(f"fascia di liquidita' non valida: {band}")
    tick = TABLE[0][1][band - 1]
    for lo, ticks in TABLE:
        if p >= lo:
            tick = ticks[band - 1]
        else:
            break
    return tick


def is_on_tick(price, band: int) -> bool:
    p = D(price)
    return p > 0 and p % tick_size(p, band) == 0


def round_to_tick(price, band: int, direction: str = "nearest") -> Decimal:
    """Arrotonda al tick: ``down`` per gli stop di un long, ``up`` per i target, ``nearest`` altrimenti.

    Il tick si legge al prezzo arrotondato: vicino a un cambio di riga (es. 9.999 in fascia 6)
    si ricontrolla per non lasciare un prezzo fuori griglia.
    """
    p = D(price)
    t = tick_size(p, band)
    if direction == "down":
        r = (p / t).to_integral_value(rounding=ROUND_FLOOR) * t
    elif direction == "up":
        r = (p / t).to_integral_value(rounding=ROUND_CEILING) * t
    elif direction == "nearest":
        r = (p / t).quantize(Decimal(1)) * t
    else:
        raise TickSizeError(f"direzione sconosciuta: {direction}")
    if r <= 0:
        raise TickSizeError(f"prezzo {price} arrotondato a zero")
    if not is_on_tick(r, band):  # attraversato un confine di riga: riprova sul nuovo tick
        return round_to_tick(r, band, direction)
    return r
