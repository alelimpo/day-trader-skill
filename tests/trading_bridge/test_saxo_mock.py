"""Gateway Saxo finto: frame dello streaming, bracket, errori di sicurezza, HTTP."""

import json
import urllib.error
import urllib.request

import pytest
from decimal import Decimal as D

from bridge.saxo import frames
from bridge.saxo.mock import ACCOUNT, TOKEN, MockSaxo, SaxoError, serve


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def bracket(side="Buy", price=25500.0, stop=25470.0, target=25560.0, amount=0.1):
    other = "Sell" if side == "Buy" else "Buy"
    return {"AccountKey": ACCOUNT, "Uic": 1001, "AssetType": "CfdOnIndex", "BuySell": side,
            "Amount": amount, "OrderType": "Limit", "OrderPrice": price, "ManualOrder": False,
            "OrderDuration": {"DurationType": "DayOrder"},
            "Orders": [{"BuySell": other, "OrderType": "Limit", "OrderPrice": target,
                        "OrderDuration": {"DurationType": "DayOrder"}},
                       {"BuySell": other, "OrderType": "StopIfTraded", "OrderPrice": stop,
                        "OrderDuration": {"DurationType": "DayOrder"}}]}


def test_frames_roundtrip_and_control():
    raw = frames.encode(7, "prices", {"Quote": {"Bid": 1.5}}) + frames.encode(8, "_heartbeat", [{"Heartbeats": []}])
    msgs = frames.decode(raw)
    assert [m.message_id for m in msgs] == [7, 8]
    assert msgs[0].payload["Quote"]["Bid"] == 1.5 and not msgs[0].is_control
    assert msgs[1].is_control
    with pytest.raises(frames.FrameError):
        frames.decode(raw[:-3])


def test_bracket_target_hit_cancels_stop():
    s = MockSaxo(clock=Clock())
    r = s.place(bracket())
    assert len(r["Orders"]) == 2
    s.set_price(1001, "25499.5")                 # ask 25500 tocca il limite: entrata eseguita
    assert s.positions[1001] == D("0.1")
    assert {o["Status"] for o in s.open_orders()} == {"Working"}   # target e stop armati
    s.set_price(1001, "25561.0")                 # bid 25560,5 >= target
    assert s.positions[1001] == 0
    assert s.open_orders() == []                 # lo stop e' stato revocato (OCO)
    assert s.realized == D("6.0")       # 60 punti x 0,1


def test_short_bracket_stop_hit():
    s = MockSaxo(clock=Clock())
    s.place(bracket(side="Sell", price=25500.0, stop=25530.0, target=25440.0, amount=0.2))
    s.set_price(1001, "25501.0")                 # bid 25500,5 >= 25500: short aperto
    assert s.positions[1001] == D("-0.2")
    s.set_price(1001, "25530.0")                 # ask 25530,5 >= stop
    assert s.positions[1001] == 0 and s.realized < 0


def test_safety_errors():
    clk = Clock()
    s = MockSaxo(clock=clk)
    s.place(bracket())
    with pytest.raises(SaxoError) as e:
        s.place(bracket(price=25400.0))
    assert e.value.status == 429                 # un ordine al secondo
    clk.t += 2
    with pytest.raises(SaxoError) as e:
        s.place(bracket())
    assert e.value.status == 409                 # identico entro 15 s
    clk.t += 2
    for bad, code in [(dict(Amount=0.15), "InvalidAmount"), (dict(OrderPrice=25500.05), "PriceNotInTickSizeIncrements"),
                      (dict(ManualOrder=True), "InvalidRequest"), (dict(Uic=9), "InstrumentNotFound")]:
        with pytest.raises(SaxoError) as e:
            s.place({**bracket(price=25300.0), **bad})
        assert e.value.code == code


def test_cancel_entry_cancels_children():
    s = MockSaxo(clock=Clock())
    r = s.place(bracket())
    s.cancel([r["OrderId"]])
    assert s.open_orders() == []
    with pytest.raises(SaxoError):
        s.cancel([r["OrderId"]])


def test_http_server():
    srv, eng = serve(MockSaxo(clock=Clock()))
    base = f"http://127.0.0.1:{srv.server_port}/sim/openapi"

    def call(method, path, body=None, token=TOKEN):
        req = urllib.request.Request(base + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"null")

    try:
        assert call("GET", "/port/v1/balances/me", token="x")[0] == 401
        st, det = call("GET", "/ref/v1/instruments/details/1001/CfdOnIndex")
        assert st == 200 and det["MinimumTradeSize"] == 0.1
        st, pc = call("POST", "/trade/v2/orders/precheck", bracket())
        assert st == 200 and pc["EstimatedCashRequired"] == pytest.approx(127.5)
        st, r = call("POST", "/trade/v2/orders", bracket())
        assert st == 200
        assert len(call("GET", "/port/v1/orders/me")[1]["Data"]) == 3
        assert call("DELETE", f"/trade/v2/orders/{r['OrderId']}?AccountKey={ACCOUNT}")[0] == 200
        assert call("GET", "/port/v1/orders/me")[1]["Data"] == []
    finally:
        srv.shutdown()
