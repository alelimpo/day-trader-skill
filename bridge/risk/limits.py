"""Limiti di rischio e modello commissioni.

I limiti sono un oggetto immutabile caricato all'avvio del bridge da un file JSON che solo
l'utente modifica a mano (``bridge/config/limits.json``). Nessun tool dell'agente puo' cambiarli:
il bridge non espone scritture su questo file e rifiuta chiavi sconosciute, cosi' un refuso
non disattiva un controllo in silenzio.

Importi in euro. Orari in ora di Roma, formato ``HH:MM``.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field, fields, replace
from decimal import Decimal

from bridge.market.ticksize import D


@dataclass(frozen=True)
class FeeModel:
    """Commissione per singolo eseguito: ``pct`` del controvalore, tra ``min_eur`` e ``max_eur``.

    Default: Saxo, azioni italiane, 2 EUR fissi a ordine sotto i 50.000 EUR di controvalore
    (da verificare sul proprio profilo). Il costo vero di ogni ordine arriva comunque dal
    precheck di Saxo. Per un profilo percentuale impostare ``pct`` e i due estremi.
    """

    pct: Decimal = Decimal("0")
    min_eur: Decimal = Decimal("2.00")
    max_eur: Decimal = Decimal("2.00")

    def commission(self, notional) -> Decimal:
        c = D(notional) * self.pct
        return min(max(c, self.min_eur), self.max_eur).quantize(Decimal("0.01"))

    def round_trip(self, notional_in, notional_out=None) -> Decimal:
        return self.commission(notional_in) + self.commission(notional_out if notional_out is not None else notional_in)


@dataclass(frozen=True)
class Limits:
    # --- capitale e dimensione ---
    capital_eur: Decimal = Decimal("10000")          # capitale dedicato (in SHADOW e' il conto virtuale)
    min_order_eur: Decimal = Decimal("2000")         # solo azioni: sotto questa cifra le commissioni pesano troppo
    max_order_eur: Decimal = Decimal("8000")
    max_position_pct: Decimal = Decimal("80")        # azioni: controvalore per titolo / capital_eur
    max_cfd_exposure_pct: Decimal = Decimal("300")   # CFD: esposizione nominale per strumento / capital_eur (leva 3x)
    margin_buffer_pct: Decimal = Decimal("50")       # CFD: margine usato al massimo meta' della cassa (chiusura forzata ESMA al 50%)
    cash_buffer_pct: Decimal = Decimal("5")
    max_fee_pct_of_notional: Decimal = Decimal("0.50")   # commissioni andata+ritorno / controvalore, in %
    max_fee_pct_of_reward: Decimal = Decimal("25")       # commissioni / guadagno lordo al target, in %
    # --- perdita ---
    require_stop: bool = True
    require_target: bool = True                      # il bracket Saxo nasce con stop e target insieme
    max_loss_per_trade_eur: Decimal = Decimal("50")  # allo stop, commissioni incluse
    max_daily_loss_eur: Decimal = Decimal("150")     # realizzato netto + rischio aperto
    min_reward_risk: Decimal = Decimal("1.0")        # al netto delle commissioni
    # --- frequenza ---
    max_entries_per_day: int = 3
    max_orders_per_day: int = 10                     # invii, modifiche incluse (MODORD = nuovo ordine)
    # --- tempo ---
    no_entries_before: str = "09:15"
    no_entries_after: str = "17:00"
    flat_by: str = "17:20"                           # prima dell'asta di chiusura: niente posizioni overnight
    min_minutes_to_flat: int = 20
    # --- dati di mercato ---
    max_quote_age_s: int = 10
    max_spread_pct: Decimal = Decimal("0.50")
    max_price_deviation_pct: Decimal = Decimal("3")  # prezzo limite/stop rispetto all'ultimo
    allow_market_orders: bool = False
    # --- antifrequenza (tassa HFT: ordini modificati/revocati entro 0,5 s) ---
    min_seconds_between_actions: Decimal = Decimal("1.0")   # per lo stesso ordine
    max_modify_cancel_ratio_pct: Decimal = Decimal("50")    # controvalore modificato+revocato / inviato, per titolo
    # --- universo ---
    allowed_markets: tuple[str, ...] = ("CFD_INDEX", "MTA")   # ETF esclusi: in Italia i loro guadagni sono
    allowed_groups: tuple[str, ...] = ("CfdOnIndex", "EQU")   # redditi di capitale e non compensano le minus
    duplicate_window_s: int = 15                     # Saxo respinge con 409 un ordine identico entro 15 s
    allowed_currencies: tuple[str, ...] = ("EUR",)
    allowed_tickers: tuple[str, ...] = ()            # vuoto = tutti quelli che passano i filtri sopra
    blocked_tickers: tuple[str, ...] = ()
    allow_short: bool = False                        # azioni
    allow_short_cfd: bool = True                     # CFD su indice: la strategia momentum e' long e short
    fees: FeeModel = field(default_factory=FeeModel)                       # azioni: 2 EUR a ordine (Saxo)
    cfd_fees: FeeModel = field(default_factory=lambda: FeeModel(Decimal(0), Decimal(0), Decimal(0)))  # CFD indice Saxo: solo spread


class LimitsError(ValueError):
    pass


_DECIMAL_FIELDS = {f.name for f in fields(Limits) if f.type in ("Decimal",)}
_TUPLE_FIELDS = {f.name for f in fields(Limits) if f.type.startswith("tuple")}


def load_limits(path: str | pathlib.Path) -> Limits:
    """Legge ``limits.json``. Le chiavi mancanti prendono il default, quelle sconosciute sono un errore."""
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(Limits)}
    unknown = set(raw) - known
    if unknown:
        raise LimitsError(f"chiavi sconosciute in {path}: {sorted(unknown)}")
    kw = {}
    for k, v in raw.items():
        if k in ("fees", "cfd_fees"):
            fk = set(v) - {"pct", "min_eur", "max_eur"}
            if fk:
                raise LimitsError(f"chiavi sconosciute in fees: {sorted(fk)}")
            kw[k] = FeeModel(**{n: D(x) for n, x in v.items()})
        elif k in _DECIMAL_FIELDS:
            kw[k] = D(v)
        elif k in _TUPLE_FIELDS:
            kw[k] = tuple(v)
        else:
            kw[k] = v
    limits = replace(Limits(), **kw)
    _sanity(limits)
    return limits


def _sanity(l: Limits) -> None:
    if l.min_order_eur > l.max_order_eur:
        raise LimitsError("min_order_eur > max_order_eur")
    if l.max_loss_per_trade_eur > l.max_daily_loss_eur:
        raise LimitsError("max_loss_per_trade_eur > max_daily_loss_eur")
    if not (l.no_entries_before < l.no_entries_after < l.flat_by <= "17:29"):
        raise LimitsError("orari incoerenti: serve no_entries_before < no_entries_after < flat_by <= 17:29")
    if not (0 < l.margin_buffer_pct <= 100):
        raise LimitsError("margin_buffer_pct deve stare tra 0 e 100")
    if l.min_seconds_between_actions < Decimal("0.6"):
        raise LimitsError("min_seconds_between_actions sotto 0,6 s: rischio tassa HFT")
