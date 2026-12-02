import json
from decimal import Decimal as D

import pytest

from bridge.risk.limits import FeeModel, Limits, LimitsError, load_limits
from bridge.risk.token import Approvals, TokenError, fingerprint
from bridge.risk.validator import OrderRequest


def test_fee_model_default_is_saxo_fixed():
    f = FeeModel()
    assert f.commission(D("21")) == D("2.00")
    assert f.commission(D("8000")) == D("2.00")
    assert f.round_trip(D("8000")) == D("4.00")


def test_fee_model_percent_profile():
    f = FeeModel(pct=D("0.0019"), min_eur=D("1.50"), max_eur=D("18.00"))
    assert f.commission(D("21")) == D("1.50")
    assert f.commission(D("5000")) == D("9.50")
    assert f.commission(D("50000")) == D("18.00")


def test_load_limits(tmp_path):
    p = tmp_path / "limits.json"
    p.write_text(json.dumps({"max_order_eur": "6000", "blocked_tickers": ["BMPS"],
                             "fees": {"pct": "0", "min_eur": "5", "max_eur": "5"}}))
    l = load_limits(p)
    assert l.max_order_eur == D("6000") and l.blocked_tickers == ("BMPS",)
    assert l.fees.commission(D("100000")) == D("5.00")
    assert l.max_daily_loss_eur == Limits().max_daily_loss_eur


@pytest.mark.parametrize("raw", [
    {"max_order_eu": "6000"},                                  # refuso
    {"min_order_eur": "9000"},                                 # min > max
    {"flat_by": "17:45"},                                      # dentro l'asta di chiusura
    {"min_seconds_between_actions": "0.2"},                    # zona HFT
])
def test_load_limits_rejects(tmp_path, raw):
    p = tmp_path / "limits.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(LimitsError):
        load_limits(p)


def make(**kw):
    base = dict(ticker="ENI", side="buy", qty=250, limit_price=D("14.236"), plan_stop=D("14.102"))
    base.update(kw)
    return OrderRequest(**base)


def test_fingerprint_changes_with_order():
    assert fingerprint(make()) == fingerprint(make())
    assert fingerprint(make()) != fingerprint(make(qty=251))


def test_token_roundtrip_and_single_use():
    a = Approvals()
    fp = fingerprint(make())
    t = a.issue(fp)
    a.verify(t, fp)
    with pytest.raises(TokenError, match="usato"):
        a.verify(t, fp)


def test_token_wrong_order_expired_forged():
    now = [1000.0]
    a = Approvals(ttl_s=60, clock=lambda: now[0])
    fp = fingerprint(make())
    t = a.issue(fp)
    with pytest.raises(TokenError, match="altro ordine"):
        a.verify(t, fingerprint(make(qty=1)))
    now[0] += 61
    with pytest.raises(TokenError, match="scaduto"):
        a.verify(t, fp)
    with pytest.raises(TokenError):
        Approvals().verify(Approvals().issue(fp), fp)   # chiave diversa = firma falsa
    with pytest.raises(TokenError, match="malformato"):
        a.verify("non-un-token", fp)
