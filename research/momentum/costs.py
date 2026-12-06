"""Costi dei CFD su indice Saxo per il backtest, con la stessa formula del validatore.

Il validatore (``bridge/risk/validator.py``) calcola il costo di un CFD come
``spread x quantita' x valore del punto + 2 x costo fisso per lato + cfd_fees``. Qui lo stesso,
con lo spread di Saxo (non quello della fonte dati) e uno slittamento per lato in punti.
Non ci sono costi di finanziamento: ogni trade apre e chiude nella stessa seduta.

Gli spread sono quelli del documento "Strumenti per day trading con capitale ridotto" (2 dicembre
2026): Germany 40 1 punto (minimo pubblicato), EU Stocks 50 circa 1,5 punti (da verificare),
Italy 40 non pubblicato. Vanno confermati nella scheda strumento di SaxoTraderGO; per questo il
backtest gira anche con lo scenario ``stress`` (spread doppio e slittamento).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from bridge.risk.validator import CFD, Instrument


@dataclass(frozen=True)
class CfdCost:
    instrument: Instrument
    spread_pts: float            # spread Saxo tipico 09:00-17:30, in punti
    slippage_pts: float = 0.0    # per lato, in punti (ordine limite al prezzo che si muove, latenza)
    # costo fisso per lato in EUR in funzione del nozionale (Tobin tax sui CFD con sottostante italiano)
    tobin_small_eur: float = 0.0
    tobin_large_eur: float = 0.0
    tobin_threshold_eur: float = 10000.0

    @property
    def point_value(self) -> float:
        return float(self.instrument.point_value)

    @property
    def min_qty(self) -> float:
        return float(self.instrument.lot)

    def points_round_trip(self) -> float:
        """Costo in punti di indice di un'andata e ritorno, esclusi i costi fissi in EUR."""
        return self.spread_pts + 2 * self.slippage_pts

    def fixed_per_side(self, notional_eur: float) -> float:
        if notional_eur <= 0:
            return 0.0
        return self.tobin_small_eur if notional_eur <= self.tobin_threshold_eur else self.tobin_large_eur

    def eur_round_trip(self, qty: float, price: float) -> float:
        notional = abs(qty) * price * self.point_value
        return self.points_round_trip() * abs(qty) * self.point_value + 2 * self.fixed_per_side(notional)

    def stressed(self, spread_mult: float = 2.0, slippage_pts: float = None) -> "CfdCost":
        slip = self.spread_pts * 0.25 if slippage_pts is None else slippage_pts
        return CfdCost(self.instrument, self.spread_pts * spread_mult, slip,
                       self.tobin_small_eur, self.tobin_large_eur, self.tobin_threshold_eur)


def _cfd(ticker, margin):
    return Instrument(ticker=ticker, market="CFD_INDEX", group=CFD, lot=Decimal("0.1"),
                      point_value=Decimal(1), margin_rate=Decimal(margin), default_tick=Decimal("0.1"))


SAXO = {
    "GER40": CfdCost(_cfd("GER40.I", "0.05"), spread_pts=1.0),
    "EU50": CfdCost(_cfd("EU50.I", "0.05"), spread_pts=1.5),
    # Italy 40: spread non pubblicato da Saxo, 8 punti e' una stima prudente (IG: 8 sul future CFD);
    # Tobin tax fissa per lato, 1 EUR fino a 10.000 EUR di nozionale e 5 EUR oltre.
    "IT40": CfdCost(_cfd("IT40.I", "0.10"), spread_pts=8.0, tobin_small_eur=1.0, tobin_large_eur=5.0),
}
