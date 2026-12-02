"""Validatore deterministico: l'unico giudice di cio' che puo' arrivare al broker.

``check()`` e' una funzione pura: stesso ordine, stesso contesto, stessi limiti danno sempre
lo stesso verdetto. Non legge orologi, socket o file: tutto arriva in ``Context``, costruito
dal bridge con lo stato fresco un istante prima. Non modifica mai l'ordine per farlo passare.

Due classi di strumenti:

- **azioni** (``EQU``, Euronext Milan): quantita' intere a lotti, commissione per ordine,
  cassa pari al controvalore, solo long salvo ``allow_short``.
- **CFD su indice** (``CfdOnIndex``, es. Germany 40): quantita' frazionarie (es. 0,1
  contratti), valore del punto, margine ESMA invece del controvalore, costo pari allo spread,
  long e short.

Due corsie:

- **entrata** (apre o aumenta una posizione): tutti i controlli; ogni violazione e' un BLOCK.
- **uscita** (riduce una posizione esistente, revoca, flatten): solo formato, tick, quantita'
  e strumento. Il resto diventa un avviso, perche' uscire deve essere sempre possibile.

Le modifiche di un ordine di entrata sono trattate come un nuovo invio, piu' i controlli
antifrequenza per la tassa HFT.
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
from bridge.risk.limits import FeeModel, Limits
from bridge.risk.token import fingerprint

ORDER_TYPES = ("limit", "market", "stop", "stop_limit")
SIDES = ("buy", "sell")
ACTIONS = ("new", "modify", "cancel")
CFD = "CfdOnIndex"
CENT = Decimal("0.01")


@dataclass(frozen=True)
class OrderRequest:
    ticker: str
    side: str                      # buy | sell
    qty: Decimal                   # azioni: intero; CFD: contratti, anche frazionari (0.1)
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
    market: str                    # chiave di calendario: MTA | ETF | CFD_INDEX
    group: str                     # EQU | ETF | CfdOnIndex ...
    currency: str = "EUR"
    lot: Decimal = Decimal(1)      # quantita' minima (azioni: lotto; CFD: es. 0.1)
    qty_increment: Optional[Decimal] = None  # passo della quantita'; None = uguale a lot
    point_value: Decimal = Decimal(1)        # EUR per punto per 1 contratto (azioni: 1)
    margin_rate: Optional[Decimal] = None    # CFD: margine iniziale (ESMA: 0.05 indici principali, 0.10 gli altri)
    extra_cost_per_side_eur: Decimal = Decimal(0)  # es. Tobin tax fissa sui CFD con sottostante italiano
    liquidity_band: int = 6        # 1..6 (Reg. UE 2017/588), solo azioni
    # TickSizeScheme di Saxo: ((prezzo massimo, tick), ...) in ordine crescente + tick oltre l'ultimo.
    # Se presente e' la fonte primaria; per le azioni senza schema si usa la tabella ESMA.
    tick_scheme: tuple = ()
    default_tick: Optional[Decimal] = None

    @property
    def is_cfd(self) -> bool:
        return self.group == CFD


class UnknownTick(ValueError):
    pass


def tick_size(price, inst: Instrument) -> Decimal:
    """Tick dello strumento al prezzo dato: schema Saxo se noto, tabella ESMA per le azioni."""
    p = D(price)
    if inst.tick_scheme:
        for high, tick in inst.tick_scheme:
            if p <= D(high):
                return D(tick)
    if inst.default_tick is not None:
        return D(inst.default_tick)
    if inst.is_cfd:
        raise UnknownTick(f"tick di {inst.ticker} sconosciuto: serve il TickSizeScheme di Saxo")
    return esma_tick_size(p, inst.liquidity_band)


def is_on_tick(price, inst: Instrument) -> bool:
    p = D(price)
    return p > 0 and p % tick_size(p, inst) == 0


@dataclass(frozen=True)
class Quote:
    last: Decimal
    bid: Optional[Decimal]
    ask: Optional[Decimal]
    ts: dt.datetime
    volatility_auction: bool = False   # titolo sospeso in asta (dal feed)


@dataclass(frozen=True)
class OrderActivity:
    """Storia di un ordine gia' inviato (per modify/cancel)."""
    last_action_ts: dt.datetime


@dataclass(frozen=True)
class DayStats:
    realized_pnl_eur: Decimal = Decimal(0)     # netto costi, oggi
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
    cash_eur: Decimal                          # azioni: liquidita'; CFD: margine disponibile
    position_qty: Decimal = Decimal(0)         # con segno: positiva long, negativa short
    position_value_eur: Decimal = Decimal(0)   # esposizione assoluta gia' aperta sullo strumento
    margin_used_eur: Decimal = Decimal(0)      # CFD: margine gia' impegnato sul conto
    day: DayStats = field(default_factory=DayStats)
    open_entry_tickers: frozenset = frozenset()  # strumenti con un'entrata gia' in corso
    order_activity: Optional[OrderActivity] = None
    recent_orders: dict = field(default_factory=dict)  # impronta -> istante d'invio (ultimi minuti)
    broker_ok: bool = True                     # token valido, streaming vivo, heartbeat fresco
    disclaimer_pending: bool = False           # Saxo ha restituito un disclaimer pre-ordine da accettare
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
    """Uscita = ordine che riduce una posizione esistente senza invertirla."""
    if o.action == "cancel":
        return "exit"
    pos, qty = D(ctx.position_qty), D(o.qty) if _is_number(o.qty) else Decimal(0)
    if o.side == "sell" and pos > 0 and qty <= pos:
        return "exit"
    if o.side == "buy" and pos < 0 and qty <= -pos:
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
    qty = D(o.qty)
    pv = D(inst.point_value)

    # ---- stato del sistema ----
    if ctx.kill_switch:
        soft("kill switch attivo: nessuna nuova entrata")
    if not ctx.broker_ok:
        soft("connessione al broker degradata (token, streaming o heartbeat)")
    if ctx.disclaimer_pending:
        soft("disclaimer: Saxo chiede di accettare un avviso prima dell'ordine, serve la tua conferma")

    # ---- fase di seduta e finestra ----
    ph = calendar.phase(ctx.now, inst.market, ctx.extra_closures)
    v.metrics["phase"] = ph.value
    if ph is not Phase.CONTINUOUS:
        soft(f"fase: mercato in {ph.value}, entrate solo in negoziazione continua")
    if ctx.quote is not None and ctx.quote.volatility_auction:
        soft("fase: strumento in asta di volatilita'")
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
    spread = None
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
            spread = q.ask - q.bid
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
    try:
        for name, p in (("limite", o.limit_price), ("stop", o.stop_price)):
            if p is not None and not is_on_tick(p, inst):
                block(f"tick: prezzo {name} {p} non multiplo del tick {tick_size(p, inst)}")
    except UnknownTick as e:
        block(f"tick: {e}")
        return v
    if q is not None:
        for name, p in (("limite", o.limit_price), ("stop", o.stop_price)):
            if p is not None:
                dev = abs(D(p) - q.last) / q.last * 100
                if dev > limits.max_price_deviation_pct:
                    soft(f"prezzo {name} {p} lontano {dev:.2f}% dall'ultimo {q.last} (max {limits.max_price_deviation_pct}%)")
    if o.order_type == "market" and not limits.allow_market_orders:
        soft("tipo: ordini a mercato disabilitati nei limiti")

    notional = (ref * qty * pv).quantize(CENT)
    v.metrics["notional_eur"] = notional

    if lane == "exit":
        v.passed = not v.blocks
        return v

    # ================= da qui solo entrate =================
    long = o.side == "buy"
    if not long:
        allowed = limits.allow_short_cfd if inst.is_cfd else limits.allow_short
        if not allowed:
            block(f"short: vendita di {qty} con {ctx.position_qty} in portafoglio, vendite allo scoperto disabilitate")
            return v
    if ctx.position_qty and (ctx.position_qty > 0) != long:
        block(f"inversione: l'ordine supera la posizione aperta ({ctx.position_qty}); prima chiudila")
        return v

    sent_at = ctx.recent_orders.get(fingerprint(o))
    if sent_at is not None and (ctx.now - sent_at).total_seconds() < limits.duplicate_window_s:
        block(f"duplicato: ordine identico inviato meno di {limits.duplicate_window_s} s fa")
    if o.ticker in ctx.open_entry_tickers:
        block(f"duplicato: entrata gia' in corso su {o.ticker}")

    # ---- dimensione ed esposizione ----
    if inst.is_cfd:
        exposure_pct = ((ctx.position_value_eur + notional) / limits.capital_eur * 100).quantize(Decimal("0.1"))
        v.metrics["exposure_pct"] = exposure_pct
        if exposure_pct > limits.max_cfd_exposure_pct:
            block(f"leva: esposizione {exposure_pct}% del capitale su {o.ticker}, max {limits.max_cfd_exposure_pct}%")
    else:
        if notional < limits.min_order_eur:
            block(f"size: controvalore {notional} EUR sotto il minimo {limits.min_order_eur}")
        pos_pct = ((ctx.position_value_eur + notional) / limits.capital_eur * 100).quantize(Decimal("0.1"))
        v.metrics["position_pct"] = pos_pct
        if pos_pct > limits.max_position_pct:
            block(f"posizione: {pos_pct}% del capitale su {o.ticker}, max {limits.max_position_pct}%")
    if notional > limits.max_order_eur:
        block(f"size: controvalore {notional} EUR oltre il massimo {limits.max_order_eur}")

    # ---- stop, target, perdita, costi ----
    stop, target = o.plan_stop, o.plan_target
    if stop is None and limits.require_stop:
        block("stop: manca lo stop protettivo del piano")
        return v
    if target is None and limits.require_target:
        block("target: manca il take-profit del piano (il bracket nasce con stop e target)")
    for name, p in (("stop", stop), ("target", target)):
        if p is not None and not is_on_tick(p, inst):
            block(f"tick: {name} del piano {p} non multiplo del tick {tick_size(p, inst)}")
    if stop is not None and (stop >= ref if long else stop <= ref):
        block(f"stop: {stop} dal lato sbagliato del prezzo di entrata {ref} per un {'long' if long else 'short'}")
        return v

    fees: FeeModel = limits.cfd_fees if inst.is_cfd else limits.fees
    spread_cost = (spread * qty * pv).quantize(CENT) if (inst.is_cfd and spread is not None) else Decimal(0)
    extra = 2 * D(inst.extra_cost_per_side_eur)

    def costs(exit_price) -> Decimal:
        return fees.round_trip(notional, (exit_price * qty * pv)) + spread_cost + extra

    loss = Decimal(0)
    if stop is not None:
        cost_stop = costs(stop)
        loss = (abs(ref - stop) * qty * pv + cost_stop).quantize(CENT)
        v.metrics["max_loss_eur"] = loss
        v.metrics["costs_round_trip_eur"] = cost_stop
        if loss > limits.max_loss_per_trade_eur:
            block(f"perdita: {loss} EUR allo stop (costi inclusi), max {limits.max_loss_per_trade_eur}")
        cost_pct = (cost_stop / notional * 100).quantize(CENT) if notional else Decimal(0)
        if cost_pct > limits.max_fee_pct_of_notional:
            block(f"costi: {cost_pct}% del controvalore, max {limits.max_fee_pct_of_notional}%: trade troppo piccolo")

    if target is not None:
        if target <= ref if long else target >= ref:
            block(f"target: {target} dal lato sbagliato del prezzo di entrata {ref}")
        else:
            cost_tgt = costs(target)
            gross = abs(target - ref) * qty * pv
            net = gross - cost_tgt
            rr = (net / loss).quantize(CENT) if loss > 0 else Decimal(0)
            v.metrics["reward_net_eur"] = net.quantize(CENT)
            v.metrics["reward_risk_net"] = rr
            if rr < limits.min_reward_risk:
                block(f"reward:risk netto {rr}, minimo {limits.min_reward_risk}")
            share = (cost_tgt / gross * 100).quantize(Decimal("0.1")) if gross else Decimal(0)
            if share > limits.max_fee_pct_of_reward:
                block(f"costi: {share}% del guadagno lordo al target, max {limits.max_fee_pct_of_reward}%")

    # ---- cassa o margine ----
    if inst.is_cfd:
        if inst.margin_rate is None:
            block(f"margine: tasso di margine di {o.ticker} sconosciuto")
        else:
            margin = (notional * D(inst.margin_rate)).quantize(CENT)
            v.metrics["margin_eur"] = margin
            cap = ctx.cash_eur * limits.margin_buffer_pct / 100
            if ctx.margin_used_eur + margin > cap:
                block(f"margine: {ctx.margin_used_eur + margin} EUR impegnati, max {cap.quantize(CENT)} "
                      f"({limits.margin_buffer_pct}% della cassa, chiusura forzata ESMA al 50%)")
    else:
        buy_fee = fees.commission(notional)
        usable = ctx.cash_eur * (1 - limits.cash_buffer_pct / 100)
        if notional + buy_fee > usable:
            block(f"cassa: servono {notional + buy_fee} EUR, disponibili {usable.quantize(CENT)} dopo il cuscinetto")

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

def _is_number(x) -> bool:
    return isinstance(x, (int, Decimal)) and not isinstance(x, bool)


def _check_format(o: OrderRequest, inst: Instrument, block) -> None:
    if o.action not in ACTIONS:
        block(f"formato: azione {o.action!r} sconosciuta")
    if o.side not in SIDES:
        block(f"formato: lato {o.side!r} non valido")
    if o.order_type not in ORDER_TYPES:
        block(f"formato: tipo {o.order_type!r} non valido")
    if not _is_number(o.qty) or D(o.qty) <= 0:
        block(f"formato: quantita' {o.qty!r} non positiva o non esatta (usa int o Decimal)")
    else:
        qty, lot = D(o.qty), D(inst.lot)
        step = D(inst.qty_increment) if inst.qty_increment else lot
        if qty < lot:
            block(f"formato: quantita' {qty} sotto il minimo {lot}")
        elif qty % step:
            block(f"formato: quantita' {qty} non multipla del passo {step}")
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
    return ((q.ask - q.bid) / mid * 100).quantize(CENT)


def _entry_ref(o: OrderRequest, q: Quote) -> Optional[Decimal]:
    """Prezzo a cui si misura il rischio: il peggiore plausibile per chi entra."""
    if o.order_type in ("limit", "stop_limit"):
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
