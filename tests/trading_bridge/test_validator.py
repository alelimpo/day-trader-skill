"""Un test per ogni regola del validatore. Scenario base: entrata long su ENI che passa."""

import dataclasses as dc
import datetime as dt
from decimal import Decimal as D

import pytest

from bridge.market.calendar import ROME
from bridge.risk.limits import FeeModel, Limits
from bridge.risk.validator import (Context, DayStats, Instrument, OrderActivity, OrderRequest,
                                   Quote, check)

NOW = dt.datetime(2026, 12, 2, 10, 30, tzinfo=ROME)
ENI = Instrument(ticker="ENI", market="MTA", group="EQU", liquidity_band=6)
L = Limits()


def order(**kw):
    base = dict(ticker="ENI", side="buy", qty=250, order_type="limit", limit_price=D("14.236"),
                plan_stop=D("14.102"), plan_target=D("14.504"))
    base.update(kw)
    return OrderRequest(**base)


def ctx(**kw):
    base = dict(now=NOW, instrument=ENI,
                quote=Quote(last=D("14.236"), bid=D("14.234"), ask=D("14.238"), ts=NOW - dt.timedelta(seconds=2)),
                cash_eur=D("10000"), position_qty=0)
    base.update(kw)
    return Context(**base)


def blocked_by(v, word):
    return any(word in b for b in v.blocks)


def test_base_entry_passes():
    v = check(order(), ctx(), L)
    assert v.passed, v.blocks
    assert v.lane == "entry"
    assert v.metrics["max_loss_eur"] <= L.max_loss_per_trade_eur
    assert v.metrics["reward_risk_net"] >= L.min_reward_risk


def test_deterministic():
    assert check(order(), ctx(), L).as_dict() == check(order(), ctx(), L).as_dict()


# ---------------------------------------------------------------- formato e universo

@pytest.mark.parametrize("kw,word", [
    (dict(qty=0), "quantita'"),
    (dict(qty=2.5), "quantita'"),
    (dict(side="hold"), "lato"),
    (dict(order_type="limit", limit_price=None), "prezzo limite"),
    (dict(ticker=" eni"), "normalizzato"),
])
def test_format(kw, word):
    v = check(order(**kw), ctx(), L)
    assert not v.passed and blocked_by(v, word)


def test_lot_size():
    v = check(order(qty=250), ctx(instrument=dc.replace(ENI, lot=100)), L)
    assert blocked_by(v, "passo 100")


@pytest.mark.parametrize("inst,word", [
    (dc.replace(ENI, market="SEDEX"), "mercato"),
    (dc.replace(ENI, group="CW"), "tipo"),
    (dc.replace(ENI, currency="USD"), "valuta"),
])
def test_universe(inst, word):
    assert blocked_by(check(order(), ctx(instrument=inst), L), word)


def test_blocked_and_allowed_lists():
    assert blocked_by(check(order(), ctx(), dc.replace(L, blocked_tickers=("ENI",))), "bloccati")
    assert blocked_by(check(order(), ctx(), dc.replace(L, allowed_tickers=("ISP",))), "ammessi")


# ---------------------------------------------------------------- stato, fase, finestra

def test_kill_switch_and_darwin():
    assert blocked_by(check(order(), ctx(kill_switch=True), L), "kill switch")
    assert blocked_by(check(order(), ctx(broker_ok=False), L), "connessione")


@pytest.mark.parametrize("h,m,word", [
    (8, 45, "fase"),          # asta di apertura
    (9, 10, "finestra"),      # prima delle 09:15
    (17, 5, "finestra"),      # dopo le 17:00
    (17, 31, "fase"),         # asta di chiusura
])
def test_session_rules(h, m, word):
    t = NOW.replace(hour=h, minute=m)
    q = Quote(last=D("14.236"), bid=D("14.234"), ask=D("14.238"), ts=t)
    assert blocked_by(check(order(), ctx(now=t, quote=q), L), word)


def test_flat_by_margin():
    lim = dc.replace(L, no_entries_after="17:10")
    t = NOW.replace(hour=17, minute=5)
    q = Quote(last=D("14.236"), bid=D("14.234"), ask=D("14.238"), ts=t)
    assert blocked_by(check(order(), ctx(now=t, quote=q), lim), "flat-by")


def test_holiday_closed():
    t = NOW.replace(month=12, day=24)
    q = Quote(last=D("14.236"), bid=D("14.234"), ask=D("14.238"), ts=t)
    assert blocked_by(check(order(), ctx(now=t, quote=q), L), "closed")


def test_volatility_auction():
    q = Quote(last=D("14.236"), bid=None, ask=None, ts=NOW, volatility_auction=True)
    assert blocked_by(check(order(), ctx(quote=q), L), "volatilita'")


# ---------------------------------------------------------------- prezzi e tick

def test_stale_quote():
    q = Quote(last=D("14.236"), bid=D("14.234"), ask=D("14.238"), ts=NOW - dt.timedelta(seconds=30))
    assert blocked_by(check(order(), ctx(quote=q), L), "vecchia")


def test_wide_spread():
    q = Quote(last=D("14.236"), bid=D("14.100"), ask=D("14.300"), ts=NOW)
    assert blocked_by(check(order(), ctx(quote=q), L), "spread")


def test_off_tick_prices():
    assert blocked_by(check(order(limit_price=D("14.237")), ctx(), L), "tick")
    assert blocked_by(check(order(plan_stop=D("14.101")), ctx(), L), "tick")
    assert blocked_by(check(order(plan_target=D("14.505")), ctx(), L), "tick")


def test_fat_finger():
    assert blocked_by(check(order(limit_price=D("15.236"), plan_stop=D("15.100"), plan_target=D("15.500")), ctx(), L), "lontano")


def test_market_orders_disabled_by_default():
    v = check(order(order_type="market", limit_price=None), ctx(), L)
    assert blocked_by(v, "mercato disabilitati")


def test_market_order_risk_measured_at_ask():
    lim = dc.replace(L, allow_market_orders=True)
    v = check(order(order_type="market", limit_price=None), ctx(), lim)
    assert v.metrics["notional_eur"] == D("3559.50")   # 250 x ask 14.238


# ---------------------------------------------------------------- size, perdita, commissioni

def test_min_and_max_size():
    assert blocked_by(check(order(qty=100), ctx(), L), "sotto il minimo")
    assert blocked_by(check(order(qty=600), ctx(), dc.replace(L, max_loss_per_trade_eur=D("150"), max_daily_loss_eur=D("300"))), "oltre il massimo")


def test_position_cap():
    v = check(order(), ctx(position_value_eur=D("5000")), L)
    assert blocked_by(v, "posizione")


def test_stop_required_and_side():
    assert blocked_by(check(order(plan_stop=None), ctx(), L), "manca lo stop")
    assert blocked_by(check(order(plan_stop=D("14.300")), ctx(), L), "lato sbagliato")


def test_loss_includes_fees():
    v = check(order(qty=350), ctx(), L)   # 46,90 di rischio prezzo + 4 di commissioni = 50,90
    assert v.metrics["costs_round_trip_eur"] == D("4.00")
    assert blocked_by(v, "perdita")


def test_fee_drag_blocks_small_trades_on_fixed_profile():
    fixed = dc.replace(L, fees=FeeModel(pct=D(0), min_eur=D("5"), max_eur=D("5")), min_order_eur=D("500"))
    v = check(order(qty=50, plan_stop=D("13.900"), plan_target=D("14.700")), ctx(), fixed)
    assert blocked_by(v, "costi")


def test_reward_risk_net_of_fees():
    v = check(order(plan_target=D("14.400")), ctx(), L)
    assert blocked_by(v, "reward:risk")


def test_cash_buffer():
    assert blocked_by(check(order(), ctx(cash_eur=D("3600")), L), "cassa")


# ---------------------------------------------------------------- giornata

def test_daily_drawdown_realized():
    v = check(order(), ctx(day=DayStats(realized_pnl_eur=D("-150"))), L)
    assert blocked_by(v, "stop per oggi")


def test_daily_drawdown_worst_case():
    v = check(order(), ctx(day=DayStats(realized_pnl_eur=D("-60"), open_risk_eur=D("60"))), L)
    assert blocked_by(v, "caso peggiore")


def test_trade_and_order_counts():
    assert blocked_by(check(order(), ctx(day=DayStats(entries_today=3)), L), "entrate oggi")
    assert blocked_by(check(order(), ctx(day=DayStats(orders_today=10)), L), "ordini oggi")


def test_duplicate_entry():
    assert blocked_by(check(order(), ctx(open_entry_tickers=frozenset({"ENI"})), L), "duplicato")


def test_short_blocked():
    v = check(order(side="sell", qty=250), ctx(position_qty=0), L)
    assert v.lane == "entry" and blocked_by(v, "short")


# ---------------------------------------------------------------- uscite: mai bloccate dai limiti

def test_exit_passes_with_warnings_outside_window_and_kill_switch():
    t = NOW.replace(hour=17, minute=22)
    q = Quote(last=D("14.236"), bid=D("14.234"), ask=D("14.238"), ts=t)
    o = OrderRequest(ticker="ENI", side="sell", qty=250, order_type="limit", limit_price=D("14.234"))
    v = check(o, ctx(now=t, quote=q, position_qty=250, kill_switch=True, day=DayStats(realized_pnl_eur=D("-500"))), L)
    assert v.lane == "exit" and v.passed, v.blocks
    assert any("kill switch" in w for w in v.warnings)


def test_exit_still_needs_valid_tick():
    o = OrderRequest(ticker="ENI", side="sell", qty=250, order_type="limit", limit_price=D("14.235"))
    assert blocked_by(check(o, ctx(position_qty=250), L), "tick")


def test_cancel_always_allowed_but_delayed_if_too_fast():
    o = OrderRequest(ticker="ENI", side="sell", qty=250, action="cancel", order_id="S1")
    v = check(o, ctx(order_activity=OrderActivity(last_action_ts=NOW - dt.timedelta(seconds=0.3))), L)
    assert v.passed and v.metrics["delay_s"] > 0


# ---------------------------------------------------------------- antifrequenza HFT

def test_modify_too_fast():
    o = order(action="modify", order_id="B1")
    v = check(o, ctx(order_activity=OrderActivity(last_action_ts=NOW - dt.timedelta(seconds=0.4))), L)
    assert blocked_by(v, "hft")


def test_modify_ratio():
    day = DayStats(sent_value_eur={"ENI": D("4000")}, modified_cancelled_value_eur={"ENI": D("2000")})
    o = order(action="modify", order_id="B1")
    v = check(o, ctx(day=day, order_activity=OrderActivity(last_action_ts=NOW - dt.timedelta(seconds=30))), L)
    assert blocked_by(v, "modificato/revocato")


# ---------------------------------------------------------------- vincoli Saxo

def test_target_required_for_native_bracket():
    assert blocked_by(check(order(plan_target=None), ctx(), L), "take-profit")


def test_duplicate_within_15_seconds():
    from bridge.risk.token import fingerprint
    o = order()
    recent = {fingerprint(o): NOW - dt.timedelta(seconds=5)}
    assert blocked_by(check(o, ctx(recent_orders=recent), L), "identico")
    old = {fingerprint(o): NOW - dt.timedelta(seconds=20)}
    assert check(o, ctx(recent_orders=old), L).passed


def test_saxo_tick_scheme_takes_precedence():
    inst = dc.replace(ENI, tick_scheme=((D("10"), D("0.001")), (D("20"), D("0.005"))), default_tick=D("0.01"))
    v = check(order(), ctx(instrument=inst), L)     # 14.236 non e' multiplo di 0.005
    assert blocked_by(v, "tick")
    ok = order(limit_price=D("14.235"), plan_stop=D("14.100"), plan_target=D("14.505"))
    assert check(ok, ctx(instrument=inst), L).passed


def test_etf_excluded_by_default():
    etf = Instrument(ticker="CSSPX", market="ETF", group="ETF")
    assert blocked_by(check(order(ticker="CSSPX"), ctx(instrument=etf), L), "non ammesso")


# ---------------------------------------------------------------- CFD su indice (Saxo)

GER = Instrument(ticker="GER40", market="CFD_INDEX", group="CfdOnIndex", lot=D("0.1"),
                 point_value=D(1), margin_rate=D("0.05"), default_tick=D("0.1"))
STX = dc.replace(GER, ticker="EU50")


def cfd_order(**kw):
    base = dict(ticker="GER40", side="buy", qty=D("0.1"), order_type="limit", limit_price=D("25500.0"),
                plan_stop=D("25470.0"), plan_target=D("25560.0"))
    base.update(kw)
    return OrderRequest(**base)


def cfd_ctx(**kw):
    base = dict(now=NOW, instrument=GER,
                quote=Quote(last=D("25500.0"), bid=D("25499.5"), ask=D("25500.5"), ts=NOW - dt.timedelta(seconds=1)),
                cash_eur=D("10000"))
    base.update(kw)
    return Context(**base)


def test_cfd_long_passes_with_margin_and_spread_cost():
    v = check(cfd_order(), cfd_ctx(), L)
    assert v.passed, v.blocks
    assert v.metrics["notional_eur"] == D("2550.00")
    assert v.metrics["margin_eur"] == D("127.50")
    assert v.metrics["costs_round_trip_eur"] == D("0.10")       # 1 punto di spread x 0,1 contratti
    assert v.metrics["max_loss_eur"] == D("3.10")


def test_cfd_short_passes_and_checks_sides():
    short = cfd_order(side="sell", qty=D("0.2"), plan_stop=D("25530.0"), plan_target=D("25440.0"))
    v = check(short, cfd_ctx(), L)
    assert v.passed and v.lane == "entry", v.blocks
    assert blocked_by(check(dc.replace(short, plan_stop=D("25470.0")), cfd_ctx(), L), "lato sbagliato")
    assert blocked_by(check(dc.replace(short, plan_target=D("25560.0")), cfd_ctx(), L), "target")
    assert blocked_by(check(short, cfd_ctx(), dc.replace(L, allow_short_cfd=False)), "short")


@pytest.mark.parametrize("qty,word", [(D("0.05"), "minimo"), (D("0.15"), "passo"), (0.1, "esatta")])
def test_cfd_fractional_qty(qty, word):
    assert blocked_by(check(cfd_order(qty=qty), cfd_ctx(), L), word)


def test_cfd_min_order_only_for_shares():
    eu = cfd_order(ticker="EU50", limit_price=D("5700.0"), plan_stop=D("5690.0"), plan_target=D("5720.0"))
    q = Quote(last=D("5700.0"), bid=D("5699.3"), ask=D("5700.8"), ts=NOW)
    v = check(eu, cfd_ctx(instrument=STX, quote=q), L)
    assert v.passed, v.blocks          # 570 EUR di nozionale, sotto min_order_eur ma ammesso


def test_cfd_margin_and_exposure():
    assert blocked_by(check(cfd_order(), cfd_ctx(cash_eur=D("200")), L), "margine")
    assert blocked_by(check(cfd_order(), cfd_ctx(margin_used_eur=D("4900")), L), "margine")
    wide = dc.replace(L, max_order_eur=D("100000"))
    assert blocked_by(check(cfd_order(), cfd_ctx(position_value_eur=D("28000")), wide), "leva")
    assert blocked_by(check(cfd_order(), cfd_ctx(instrument=dc.replace(GER, margin_rate=None)), L), "margine")


def test_cfd_extended_hours_exit_only():
    late = dt.datetime(2026, 12, 2, 20, 0, tzinfo=ROME)
    q = Quote(last=D("25500.0"), bid=D("25499.0"), ask=D("25501.0"), ts=late)
    v = check(cfd_order(), cfd_ctx(now=late, quote=q), L)
    assert blocked_by(v, "extended")
    cover = cfd_order(side="buy", qty=D("0.2"))
    v = check(cover, cfd_ctx(now=late, quote=q, position_qty=D("-0.2")), L)
    assert v.passed and v.lane == "exit", v.blocks
    assert any("extended" in w for w in v.warnings)


def test_cfd_reversal_is_an_entry_and_blocked():
    v = check(cfd_order(qty=D("0.3")), cfd_ctx(position_qty=D("-0.1")), L)
    assert v.lane == "entry" and blocked_by(v, "inversione")


def test_cfd_needs_saxo_tick():
    v = check(cfd_order(), cfd_ctx(instrument=dc.replace(GER, default_tick=None)), L)
    assert blocked_by(v, "TickSizeScheme")
    v = check(cfd_order(limit_price=D("25500.05")), cfd_ctx(), L)
    assert blocked_by(v, "tick")


def test_cfd_disclaimer_blocks_entries():
    assert blocked_by(check(cfd_order(), cfd_ctx(disclaimer_pending=True), L), "disclaimer")


def test_cfd_italy40_fixed_extra_cost():
    ita = dc.replace(GER, ticker="IT40", margin_rate=D("0.10"), extra_cost_per_side_eur=D("1"), default_tick=D("1"))
    o = cfd_order(ticker="IT40", limit_price=D("43000"), plan_stop=D("42960"), plan_target=D("43080"))
    q = Quote(last=D("43000"), bid=D("42997"), ask=D("43003"), ts=NOW)
    v = check(o, cfd_ctx(instrument=ita, quote=q), L)
    # a 0,1 contratti la Tobin fissa mangia un terzo del guadagno: il validatore lo ferma
    assert blocked_by(v, "costi") and blocked_by(v, "reward:risk")
    assert v.metrics["costs_round_trip_eur"] == D("2.60")   # spread 6 x 0,1 + 1 EUR per lato
    assert v.metrics["margin_eur"] == D("430.00")
