"""Validatore deterministico: l'unico giudice di cio' che puo' arrivare al broker.

``check()`` e' una funzione pura: stesso ordine, stesso contesto, stessi limiti danno sempre
lo stesso verdetto. Non legge orologi, socket o file: tutto arriva in ``Context``, costruito
dal bridge con lo stato fresco un istante prima. Non modifica mai l'ordine per farlo passare.

Due corsie:

- **entrata** (apre o aumenta una posizione): tutti i controlli; ogni violazione e' un BLOCK.
- **uscita** (riduce una posizione esistente, revoca, flatten): solo formato, tick, quantita'
  e strumento. Il resto diventa un avviso, perche' uscire deve essere sempre possibile.

Le modifiche (``MODORD``) di un ordine di entrata sono trattate come un nuovo invio, piu' i
controlli antifrequenza per la tassa HFT.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Optional

from bridge.market import calendar
from bridge.market.calendar import Phase
from bridge.market.ticksize import D
from bridge.market.ticksize import tick_size as esma_tick_size
from bridge.risk.limits import Limits
from bridge.risk.token import fingerprint

ORDER_TYPES = ("limit", "market", "stop", "stop_limit")
SIDES = ("buy", "sell")
ACTIONS = ("new", "modify", "cancel")


@dataclass(frozen=True)
class OrderRequest:
    ticker: str
    side: str                      # buy | sell
    qty: int
    order_type: str = "limit"      # limit | market | stop | stop_limit
    limit_price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None   # prezzo di attivazione per stop e stop_limit
    plan_stop: Optional[Decimal] = None    # stop protettivo del piano (entrate)
    plan_target: Optional[Decimal] = None  # target del piano (entrate)
    action: str = "new"            # new | modify | cancel
    order_id: Optional[str] = None # richiesto per modify e cancel


@dataclass(frozen=True)
class Instrument:
    ticker: str
    market: str                    # MTA | ETF (chiave di calendar.SESSIONS)
    group: str                     # EQU | ETF | ...
    currency: str = "EUR"
    lot: int = 1
    liquidity_band: int = 6        # 1..6 (Reg. UE 2017/588); ETF azionari: 6
    # TickSizeScheme di Saxo: ((prezzo massimo, tick), ...) in ordine crescente + tick oltre l'ultimo.
    # Se presente e' la fonte primaria; altrimenti si usa la tabella ESMA con liquidity_band.
    tick_scheme: tuple = ()
    default_tick: Optional[Decimal] = None


def tick_size(price, inst: "Instrument") -> Decimal:
    """Tick dello strumento al prezzo dato: schema Saxo se noto, tabella ESMA altrimenti."""
    p = D(price)
    if inst.tick_scheme:
        for high, tick in inst.tick_scheme:
            if p <= D(high):
                return D(tick)
        if inst.default_tick is not None:
            return D(inst.default_tick)
    return esma_tick_size(p, inst.liquidity_band)


def is_on_tick(price, inst: "Instrument") -> bool:
    p = D(price)
    return p > 0 and p % tick_size(p, inst) == 0


@dataclass(frozen=True)
class Quote:
    last: Decimal
    bid: Optional[Decimal]
    ask: Optional[Decimal]
    ts: dt.datetime
    volatility_auction: bool = False   # da PRICE_AUCT sul datafeed


@dataclass(frozen=True)
class OrderActivity:
    """Storia di un ordine gia' inviato (per modify/cancel)."""
    last_action_ts: dt.datetime


@dataclass(frozen=True)
class DayStats:
    realized_pnl_eur: Decimal = Decimal(0)     # netto commissioni, oggi
    open_risk_eur: Decimal = Decimal(0)        # somma delle perdite massime allo stop delle posizioni aperte
    entries_today: int = 0
    orders_today: int = 0
    sent_value_eur: dict = field(default_factory=dict)            # ticker -> controvalore inviato oggi
    modified_cancelled_value_eur: dict = field(default_factory=dict)  # ticker -> controvalore modificato/revocato


@dataclass(frozen=True)
class Context:
    now: dt.datetime
    instrument: Instrument
    quote: Optional[Quote]
    cash_eur: Decimal
    position_qty: int                          # quantita' detenuta del titolo (>= 0)
    position_value_eur: Decimal = Decimal(0)
    day: DayStats = field(default_factory=DayStats)
    open_entry_tickers: frozenset = frozenset()  # titoli con un'entrata gia' in corso
    order_activity: Optional[OrderActivity] = None
    recent_orders: dict = field(default_factory=dict)  # impronta -> istante d'invio (ultimi minuti)
    broker_ok: bool = True                     # token valido, streaming vivo, heartbeat fresco
    kill_switch: bool = False
    extra_closures: frozenset = frozenset()


@dataclass
class Verdict:
    passed: bool
    lane: str                                  # entry | exit
    blocks: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"verdict": "PASS" if self.passed else "BLOCK", "lane": self.lane,
                "blocks": self.blocks, "warnings": self.warnings,
                "metrics": {k: str(v) for k, v in self.metrics.items()}}


def lane_of(o: OrderRequest, ctx: Context) -> str:
    if o.action == "cancel":
        return "exit"
    if o.side == "sell" and o.qty <= ctx.position_qty:
        return "exit"
    return "entry"


def check(o: OrderRequest, ctx: Context, limits: Limits) -> Verdict:
    lane = lane_of(o, ctx)
    v = Verdict(passed=False, lane=lane)
    block = v.blocks.append
    soft = block if lane == "entry" else v.warnings.append  # sulle uscite i limiti sono solo avvisi

    # ---- revoche: sempre ammesse, si controlla solo l'antifrequenza (diventa un ritardo) ----
    if o.action == "cancel":
        if not o.order_id:
            block("formato: revoca senza order_id")
        wait = _hft_wait(ctx, limits)
        if wait > 0:
            v.metrics["delay_s"] = wait
            v.warnings.append(f"hft: revoca da ritardare di {wait} s (azione precedente troppo vicina)")
        v.passed = not v.blocks
        return v

    inst = ctx.instrument
    _check_format(o, inst, block)
    _check_universe(o, inst, limits, block if lane == "entry" else v.warnings.append)
    if v.blocks:
        return v

    # ---- stato del sistema ----
    if ctx.kill_switch:
        soft("kill switch attivo: nessuna nuova entrata")
    if not ctx.broker_ok:
        soft("connessione al broker degradata (token, streaming o heartbeat)")

    # ---- fase di seduta e finestra ----
    ph = calendar.phase(ctx.now, inst.market, ctx.extra_closures)
    v.metrics["phase"] = ph.value
    if ph is not Phase.CONTINUOUS:
        soft(f"fase: mercato in {ph.value}, ordini solo in negoziazione continua")
    if ctx.quote is not None and ctx.quote.volatility_auction:
        soft("fase: titolo in asta di volatilita'")
    local = calendar.to_rome(ctx.now)
    hhmm = local.strftime("%H:%M")
    if lane == "entry":
        if hhmm < limits.no_entries_before or hhmm >= limits.no_entries_after:
            block(f"finestra: entrate ammesse {limits.no_entries_before}-{limits.no_entries_after}, ora {hhmm}")
        flat = calendar.at(local.date(), limits.flat_by)
        mins_left = (flat - local).total_seconds() / 60
        if mins_left < limits.min_minutes_to_flat:
            block(f"flat-by: mancano {int(mins_left)} min alle {limits.flat_by}, minimo {limits.min_minutes_to_flat}")

    # ---- prezzo di riferimento ----
    q = ctx.quote
    if q is None:
        soft("prezzi: nessuna quotazione disponibile")
        ref = o.limit_price or o.stop_price
    else:
        age = (ctx.now - q.ts).total_seconds()
        v.metrics["quote_age_s"] = round(age, 1)
        if age > limits.max_quote_age_s:
            soft(f"prezzi: quotazione vecchia di {int(age)} s (max {limits.max_quote_age_s})")
        spread_pct = _spread_pct(q)
        if spread_pct is not None:
            v.metrics["spread_pct"] = spread_pct
            if spread_pct > limits.max_spread_pct:
                soft(f"spread {spread_pct}% oltre {limits.max_spread_pct}%")
        elif o.order_type == "market":
            soft("prezzi: book assente, spread non misurabile per un ordine a mercato")
        ref = _entry_ref(o, q)
    if ref is None:
        block("prezzi: impossibile stabilire il prezzo dell'ordine")
        return v

    # ---- tick e distanza dal mercato ----
    for name, p in (("limite", o.limit_price), ("stop", o.stop_price)):
        if p is not None and not is_on_tick(p, inst):
            block(f"tick: prezzo {name} {p} non multiplo del tick {tick_size(p, inst)}")
    if q is not None:
        for name, p in (("limite", o.limit_price), ("stop", o.stop_price)):
            if p is not None:
                dev = abs(D(p) - q.last) / q.last * 100
                if dev > limits.max_price_deviation_pct:
                    soft(f"prezzo {name} {p} lontano {dev:.2f}% dall'ultimo {q.last} (max {limits.max_price_deviation_pct}%)")
    if o.order_type == "market" and not limits.allow_market_orders:
        soft("tipo: ordini a mercato disabilitati nei limiti")

    notional = (ref * o.qty).quantize(Decimal("0.01"))
    v.metrics["notional_eur"] = notional

    if lane == "exit":
        if o.qty > ctx.position_qty:
            block(f"quantita': vendita di {o.qty} oltre i {ctx.position_qty} detenuti")
        v.passed = not v.blocks
        return v

    # ================= da qui solo entrate =================
    if o.side == "sell" and not limits.allow_short:
        block(f"short: vendita di {o.qty} con {ctx.position_qty} in portafoglio, vendite allo scoperto disabilitate")
        return v
    sent_at = ctx.recent_orders.get(fingerprint(o))
    if sent_at is not None and (ctx.now - sent_at).total_seconds() < limits.duplicate_window_s:
        block(f"duplicato: ordine identico inviato meno di {limits.duplicate_window_s} s fa")
    if o.ticker in ctx.open_entry_tickers:
        block(f"duplicato: entrata gia' in corso su {o.ticker}")

    # ---- dimensione ----
    if notional < limits.min_order_eur:
        block(f"size: controvalore {notional} EUR sotto il minimo {limits.min_order_eur}")
    if notional > limits.max_order_eur:
        block(f"size: controvalore {notional} EUR oltre il massimo {limits.max_order_eur}")
    pos_after = ctx.position_value_eur + notional
    pos_pct = (pos_after / limits.capital_eur * 100).quantize(Decimal("0.1"))
    v.metrics["position_pct"] = pos_pct
    if pos_pct > limits.max_position_pct:
        block(f"posizione: {pos_pct}% del capitale su {o.ticker}, max {limits.max_position_pct}%")

    # ---- stop, target, perdita, commissioni ----
    stop, target = o.plan_stop, o.plan_target
    if stop is None and limits.require_stop:
        block("stop: manca lo stop protettivo del piano")
        return v
    if target is None and limits.require_target:
        block("target: manca il take-profit del piano (il bracket nasce con stop e target)")
    if stop is not None and not is_on_tick(stop, inst):
        block(f"tick: stop del piano {stop} non multiplo del tick {tick_size(stop, inst)}")
    if target is not None and not is_on_tick(target, inst):
        block(f"tick: target del piano {target} non multiplo del tick {tick_size(target, inst)}")
    if stop is not None and stop >= ref:
        block(f"stop: {stop} non sotto il prezzo di entrata {ref}")
        return v
    fees_stop = limits.fees.round_trip(notional, stop * o.qty) if stop is not None else Decimal(0)
    loss = ((ref - stop) * o.qty + fees_stop).quantize(Decimal("0.01")) if stop is not None else Decimal(0)
    v.metrics["max_loss_eur"] = loss
    v.metrics["fees_round_trip_eur"] = fees_stop
    if loss > limits.max_loss_per_trade_eur:
        block(f"perdita: {loss} EUR allo stop (commissioni incluse), max {limits.max_loss_per_trade_eur}")
    fee_pct = (fees_stop / notional * 100).quantize(Decimal("0.01")) if notional else Decimal(0)
    if fee_pct > limits.max_fee_pct_of_notional:
        block(f"commissioni: {fee_pct}% del controvalore, max {limits.max_fee_pct_of_notional}%: trade troppo piccolo")

    if target is not None:
        if target <= ref:
            block(f"target: {target} non sopra il prezzo di entrata {ref}")
        else:
            fees_tgt = limits.fees.round_trip(notional, target * o.qty)
            gross = (target - ref) * o.qty
            net = gross - fees_tgt
            rr = (net / loss).quantize(Decimal("0.01")) if loss > 0 else Decimal(0)
            v.metrics["reward_net_eur"] = net.quantize(Decimal("0.01"))
            v.metrics["reward_risk_net"] = rr
            if rr < limits.min_reward_risk:
                block(f"reward:risk netto {rr}, minimo {limits.min_reward_risk}")
            share = (fees_tgt / gross * 100).quantize(Decimal("0.1"))
            if share > limits.max_fee_pct_of_reward:
                block(f"commissioni: {share}% del guadagno lordo al target, max {limits.max_fee_pct_of_reward}%")

    # ---- cassa ----
    buy_fee = limits.fees.commission(notional)
    usable = ctx.cash_eur * (1 - limits.cash_buffer_pct / 100)
    if notional + buy_fee > usable:
        block(f"cassa: servono {notional + buy_fee} EUR, disponibili {usable.quantize(Decimal('0.01'))} dopo il cuscinetto")

    # ---- giornata ----
    d = ctx.day
    if -d.realized_pnl_eur >= limits.max_daily_loss_eur:
        block(f"drawdown: perdita realizzata oggi {-d.realized_pnl_eur} EUR, limite {limits.max_daily_loss_eur}: stop per oggi")
    worst = -d.realized_pnl_eur + d.open_risk_eur + loss
    v.metrics["daily_worst_case_eur"] = worst
    if worst > limits.max_daily_loss_eur:
        block(f"drawdown: caso peggiore oggi {worst} EUR (realizzato + rischio aperto + questo), limite {limits.max_daily_loss_eur}")
    if d.entries_today >= limits.max_entries_per_day:
        block(f"frequenza: {d.entries_today} entrate oggi, max {limits.max_entries_per_day}")
    if d.orders_today >= limits.max_orders_per_day:
        block(f"frequenza: {d.orders_today} ordini oggi, max {limits.max_orders_per_day}")

    # ---- modifiche: antifrequenza HFT ----
    if o.action == "modify":
        if not o.order_id:
            block("formato: modifica senza order_id")
        wait = _hft_wait(ctx, limits)
        if wait > 0:
            block(f"hft: modifica a meno di {limits.min_seconds_between_actions} s dall'azione precedente")
        sent = D(d.sent_value_eur.get(o.ticker, 0)) + notional
        mod = D(d.modified_cancelled_value_eur.get(o.ticker, 0)) + notional
        ratio = (mod / sent * 100).quantize(Decimal("0.1")) if sent else Decimal(0)
        v.metrics["modify_cancel_ratio_pct"] = ratio
        if ratio > limits.max_modify_cancel_ratio_pct:
            block(f"hft: modificato/revocato {ratio}% dell'inviato su {o.ticker}, max {limits.max_modify_cancel_ratio_pct}%")

    v.passed = not v.blocks
    return v


# --------------------------------------------------------------------------- helpers

def _check_format(o: OrderRequest, inst: Instrument, block) -> None:
    if o.action not in ACTIONS:
        block(f"formato: azione {o.action!r} sconosciuta")
    if o.side not in SIDES:
        block(f"formato: lato {o.side!r} non valido")
    if o.order_type not in ORDER_TYPES:
        block(f"formato: tipo {o.order_type!r} non valido")
    if not isinstance(o.qty, int) or isinstance(o.qty, bool) or o.qty <= 0:
        block(f"formato: quantita' {o.qty!r} non intera positiva")
    elif o.qty % max(inst.lot, 1):
        block(f"formato: quantita' {o.qty} non multipla del lotto {inst.lot}")
    if o.order_type in ("limit", "stop_limit") and (o.limit_price is None or o.limit_price <= 0):
        block("formato: ordine limite senza prezzo limite valido")
    if o.order_type in ("stop", "stop_limit") and (o.stop_price is None or o.stop_price <= 0):
        block("formato: ordine stop senza prezzo di attivazione valido")
    if o.order_type == "market" and (o.limit_price is not None or o.stop_price is not None):
        block("formato: ordine a mercato con prezzi indicati")
    if not o.ticker or o.ticker != o.ticker.strip().upper():
        block(f"formato: ticker {o.ticker!r} vuoto o non normalizzato (maiuscolo, senza spazi)")


def _check_universe(o: OrderRequest, inst: Instrument, limits: Limits, flag) -> None:
    if o.ticker != inst.ticker:
        flag(f"strumento: ordine su {o.ticker} ma anagrafica di {inst.ticker}")
    if o.ticker in limits.blocked_tickers:
        flag(f"strumento: {o.ticker} nella lista bloccati")
    if limits.allowed_tickers and o.ticker not in limits.allowed_tickers:
        flag(f"strumento: {o.ticker} non nella lista ammessi")
    if inst.market not in limits.allowed_markets:
        flag(f"strumento: mercato {inst.market} non ammesso")
    if inst.group not in limits.allowed_groups:
        flag(f"strumento: tipo {inst.group} non ammesso")
    if inst.currency not in limits.allowed_currencies:
        flag(f"strumento: valuta {inst.currency} non ammessa")


def _spread_pct(q: Quote) -> Optional[Decimal]:
    if not q.bid or not q.ask or q.bid <= 0 or q.ask < q.bid:
        return None
    mid = (q.bid + q.ask) / 2
    return ((q.ask - q.bid) / mid * 100).quantize(Decimal("0.01"))


def _entry_ref(o: OrderRequest, q: Quote) -> Optional[Decimal]:
    """Prezzo a cui si misura il rischio: il peggiore plausibile per chi entra."""
    if o.order_type == "limit":
        return o.limit_price
    if o.order_type == "stop_limit":
        return o.limit_price
    if o.side == "buy":
        candidates = [p for p in (o.stop_price, q.ask, q.last) if p]
        return max(candidates) if candidates else None
    candidates = [p for p in (o.stop_price, q.bid, q.last) if p]
    return min(candidates) if candidates else None


def _hft_wait(ctx: Context, limits: Limits) -> Decimal:
    if ctx.order_activity is None:
        return Decimal(0)
    elapsed = D((ctx.now - ctx.order_activity.last_action_ts).total_seconds())
    return max(Decimal(0), limits.min_seconds_between_actions - elapsed)
