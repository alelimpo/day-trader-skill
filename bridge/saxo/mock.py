"""Gateway Saxo finto, offline, per i test del bridge (step 4).

Riproduce il sottoinsieme di OpenAPI che il bridge usa, con gli stessi percorsi, gli stessi
nomi di campo e gli stessi errori che contano per la sicurezza:

- ``GET  /ref/v1/instruments/details/{uic}/{asset_type}``: anagrafica (tick, minimo, orari)
- ``GET  /trade/v1/infoprices?Uic=&AssetType=``: quotazione
- ``POST /trade/v2/orders/precheck``: costo stimato e margine
- ``POST /trade/v2/orders``: ordine con ``Orders`` correlati (bracket: entrata + target + stop)
- ``DELETE /trade/v2/orders/{ids}?AccountKey=``: revoca
- ``GET  /port/v1/orders/me``, ``/port/v1/positions/me``, ``/port/v1/balances/me``

Errori riprodotti: 401 senza token, 409 per un ordine identico entro 15 s, 429 oltre un
ordine al secondo, 400 per quantita' o prezzo fuori regola. I prezzi li muove il test con
``set_price``; gli ordini si eseguono quando il prezzo li attraversa (stop e target compresi).

``MockSaxo`` e' il motore (puro, con orologio iniettabile); ``serve()`` lo espone in HTTP
sulla porta locale indicata, con la sola libreria standard.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

TOKEN = "mock-token"
ACCOUNT = "MOCK-ACC-1"

# Anagrafica di prova: valori plausibili, i veri arrivano da Saxo.
INSTRUMENTS = {
    (1001, "CfdOnIndex"): dict(Symbol="GER40.I", Description="Germany 40", CurrencyCode="EUR",
                               MinimumTradeSize=0.1, AmountDecimals=1, TickSize=0.1, PointValue=1,
                               MarginRate=0.05, Exchange="CFD_INDEX"),
    (1002, "CfdOnIndex"): dict(Symbol="EU50.I", Description="EU Stocks 50", CurrencyCode="EUR",
                               MinimumTradeSize=0.1, AmountDecimals=1, TickSize=0.1, PointValue=1,
                               MarginRate=0.05, Exchange="CFD_INDEX"),
    (1003, "CfdOnIndex"): dict(Symbol="IT40.I", Description="Italy 40", CurrencyCode="EUR",
                               MinimumTradeSize=0.1, AmountDecimals=1, TickSize=1, PointValue=1,
                               MarginRate=0.10, Exchange="CFD_INDEX"),
}


class SaxoError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message

    def body(self) -> dict:
        return {"ErrorCode": self.code, "Message": self.message}


def _d(x) -> Decimal:
    return Decimal(str(x))


@dataclass
class Order:
    order_id: str
    uic: int
    asset_type: str
    side: str            # Buy | Sell
    amount: Decimal
    order_type: str      # Limit | Market | Stop | StopLimit
    price: Decimal | None
    status: str = "Working"     # Working | Parked (figli in attesa dell'entrata) | Filled | Cancelled
    parent: str | None = None
    siblings: list = field(default_factory=list)   # OCO tra target e stop
    fill_price: Decimal | None = None

    def view(self) -> dict:
        return {"OrderId": self.order_id, "Uic": self.uic, "AssetType": self.asset_type,
                "BuySell": self.side, "Amount": float(self.amount), "OpenOrderType": self.order_type,
                "Price": float(self.price) if self.price is not None else None, "Status": self.status,
                "RelatedOpenOrders": [{"OrderId": s} for s in self.siblings]}


class MockSaxo:
    def __init__(self, cash_eur=10000, clock=time.monotonic, spread_points=1):
        self.clock = clock
        self.cash = _d(cash_eur)
        self.spread = _d(spread_points)
        self.prices: dict[int, Decimal] = {1001: _d("25500.0"), 1002: _d("5700.0"), 1003: _d("43000")}
        self.orders: dict[str, Order] = {}
        self.positions: dict[int, Decimal] = {}       # uic -> quantita' con segno
        self.avg_price: dict[int, Decimal] = {}
        self.realized = Decimal(0)
        self.fills: list[dict] = []
        self._ids = itertools.count(76000001)
        self._recent: dict[str, float] = {}           # impronta corpo -> istante
        self._last_order_ts: float | None = None
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ prezzi
    def quote(self, uic: int) -> dict:
        p = self.prices[uic]
        half = self.spread / 2
        return {"Uic": uic, "Quote": {"Bid": float(p - half), "Ask": float(p + half), "Mid": float(p)},
                "PriceInfoDetails": {"LastTraded": float(p)}}

    def set_price(self, uic: int, price) -> None:
        with self.lock:
            self.prices[uic] = _d(price)
            self._match(uic)

    # ------------------------------------------------------------------ ordini
    def precheck(self, body: dict) -> dict:
        uic, inst, amount, price = self._validate(body)
        notional = amount * price * _d(inst["PointValue"])
        margin = notional * _d(inst["MarginRate"])
        return {"PreCheckResult": "Ok", "EstimatedCashRequired": float(margin),
                "Cost": {"Long": {"TotalCost": 0}, "Short": {"TotalCost": 0}},
                "MarginImpactBuySell": {"InitialMarginAvailableAfterOrder": float(self.cash - margin)}}

    def place(self, body: dict) -> dict:
        with self.lock:
            now = self.clock()
            if self._last_order_ts is not None and now - self._last_order_ts < 1:
                raise SaxoError(429, "RateLimitExceeded", "Massimo un ordine al secondo per sessione")
            fp = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            t = self._recent.get(fp)
            if t is not None and now - t < 15:
                raise SaxoError(409, "DuplicateOrder", "Ordine identico inviato meno di 15 s fa")
            uic, inst, amount, price = self._validate(body)
            if body.get("ManualOrder") is not False:
                raise SaxoError(400, "InvalidRequest", "ManualOrder deve essere false per un ordine automatico")
            children = body.get("Orders", [])
            for c in children:
                self._validate({**c, "Uic": uic, "AssetType": body["AssetType"], "Amount": body["Amount"]})
            self._recent[fp] = now
            self._last_order_ts = now
            entry = self._new(uic, body, amount, price)
            out = {"OrderId": entry.order_id, "Orders": []}
            kids = [self._new(uic, c, amount, _d(c["OrderPrice"]), parent=entry.order_id) for c in children]
            for k in kids:
                k.siblings = [x.order_id for x in kids if x is not k]
                out["Orders"].append({"OrderId": k.order_id})
            self._match(uic)
            return out

    def cancel(self, order_ids: list[str]) -> None:
        with self.lock:
            for oid in order_ids:
                o = self.orders.get(oid)
                if o is None or o.status in ("Filled", "Cancelled"):
                    raise SaxoError(404, "OrderNotFound", f"Ordine {oid} inesistente o gia' chiuso")
                o.status = "Cancelled"
                for k in self.orders.values():       # revocare l'entrata revoca anche i figli
                    if k.parent == oid and k.status in ("Working", "Parked"):
                        k.status = "Cancelled"

    def open_orders(self) -> list[dict]:
        return [o.view() for o in self.orders.values() if o.status in ("Working", "Parked")]

    def open_positions(self) -> list[dict]:
        return [{"PositionBase": {"Uic": u, "AssetType": "CfdOnIndex", "Amount": float(q),
                                  "OpenPrice": float(self.avg_price[u])}}
                for u, q in self.positions.items() if q]

    def balance(self) -> dict:
        margin = sum(abs(q) * self.prices[u] * _d(INSTRUMENTS[(u, "CfdOnIndex")]["MarginRate"])
                     for u, q in self.positions.items())
        return {"CashBalance": float(self.cash + self.realized), "MarginUsedByCurrentPositions": float(margin),
                "MarginAvailableForTrading": float(self.cash + self.realized - margin), "Currency": "EUR"}

    # ------------------------------------------------------------------ interni
    def _validate(self, body: dict):
        key = (int(body.get("Uic", 0)), body.get("AssetType"))
        inst = INSTRUMENTS.get(key)
        if inst is None:
            raise SaxoError(400, "InstrumentNotFound", f"Strumento {key} sconosciuto")
        amount = _d(body.get("Amount", 0))
        step = _d(inst["MinimumTradeSize"])
        if amount < step or amount % step:
            raise SaxoError(400, "InvalidAmount", f"Quantita' {amount} non valida (minimo e passo {step})")
        otype = body.get("OrderType")
        if otype == "Market":
            price = self.prices[key[0]]
        else:
            if body.get("OrderPrice") is None:
                raise SaxoError(400, "InvalidPrice", "OrderPrice mancante")
            price = _d(body["OrderPrice"])
            if price % _d(inst["TickSize"]):
                raise SaxoError(400, "PriceNotInTickSizeIncrements", f"Prezzo {price} fuori tick {inst['TickSize']}")
        return key[0], inst, amount, price

    def _new(self, uic, body, amount, price, parent=None) -> Order:
        o = Order(order_id=str(next(self._ids)), uic=uic, asset_type=body.get("AssetType", "CfdOnIndex"),
                  side=body["BuySell"], amount=amount, order_type=body["OrderType"],
                  price=None if body["OrderType"] == "Market" else price,
                  status="Parked" if parent else "Working", parent=parent)
        self.orders[o.order_id] = o
        return o

    def _match(self, uic: int) -> None:
        p = self.prices[uic]
        half = self.spread / 2
        bid, ask = p - half, p + half
        changed = True
        while changed:
            changed = False
            for o in list(self.orders.values()):
                if o.uic != uic or o.status != "Working":
                    continue
                buy = o.side == "Buy"
                fill = None
                if o.order_type == "Market":
                    fill = ask if buy else bid
                elif o.order_type == "Limit" and (ask <= o.price if buy else bid >= o.price):
                    fill = o.price
                elif o.order_type in ("Stop", "StopIfTraded") and (ask >= o.price if buy else bid <= o.price):
                    fill = ask if buy else bid
                if fill is not None:
                    self._fill(o, fill)
                    changed = True

    def _fill(self, o: Order, price: Decimal) -> None:
        o.status, o.fill_price = "Filled", price
        signed = o.amount if o.side == "Buy" else -o.amount
        pos = self.positions.get(o.uic, Decimal(0))
        pv = _d(INSTRUMENTS[(o.uic, o.asset_type)]["PointValue"])
        if pos and (pos > 0) != (signed > 0):               # riduce: realizza
            closed = min(abs(pos), abs(signed))
            direction = 1 if pos > 0 else -1
            self.realized += (price - self.avg_price[o.uic]) * closed * pv * direction
        elif pos == 0:
            self.avg_price[o.uic] = price
        else:
            self.avg_price[o.uic] = (self.avg_price[o.uic] * abs(pos) + price * abs(signed)) / (abs(pos) + abs(signed))
        self.positions[o.uic] = pos + signed
        self.fills.append({"OrderId": o.order_id, "Uic": o.uic, "BuySell": o.side,
                           "Amount": float(o.amount), "Price": float(price)})
        for k in self.orders.values():
            if k.parent == o.order_id and k.status == "Parked":
                k.status = "Working"                        # l'entrata e' eseguita: armo target e stop
        for sid in o.siblings:                              # OCO: eseguito uno, revoco l'altro
            s = self.orders[sid]
            if s.status in ("Working", "Parked"):
                s.status = "Cancelled"


# ---------------------------------------------------------------------- HTTP

_ROUTES = [
    ("GET", re.compile(r"^/ref/v1/instruments/details/(\d+)/(\w+)$"), "details"),
    ("GET", re.compile(r"^/trade/v1/infoprices$"), "infoprice"),
    ("POST", re.compile(r"^/trade/v2/orders/precheck$"), "precheck"),
    ("POST", re.compile(r"^/trade/v2/orders$"), "place"),
    ("DELETE", re.compile(r"^/trade/v2/orders/([\d,]+)$"), "cancel"),
    ("GET", re.compile(r"^/port/v1/orders/me$"), "orders"),
    ("GET", re.compile(r"^/port/v1/positions/me$"), "positions"),
    ("GET", re.compile(r"^/port/v1/balances/me$"), "balance"),
]


def make_handler(engine: MockSaxo, prefix: str = "/sim/openapi"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silenzioso nei test
            pass

        def _send(self, status: int, payload=None):
            data = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(status)
            if data:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _dispatch(self, method: str):
            if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                return self._send(401, {"ErrorCode": "Unauthorized", "Message": "Token mancante o scaduto"})
            url = urlparse(self.path)
            path = url.path[len(prefix):] if url.path.startswith(prefix) else url.path
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            for m, rx, name in _ROUTES:
                hit = rx.match(path)
                if m == method and hit:
                    break
            else:
                return self._send(404, {"ErrorCode": "NotFound", "Message": path})
            try:
                body = None
                if method == "POST":
                    n = int(self.headers.get("Content-Length", 0))
                    body = json.loads(self.rfile.read(n) or b"{}")
                with engine.lock:
                    if name == "details":
                        inst = INSTRUMENTS.get((int(hit.group(1)), hit.group(2)))
                        if inst is None:
                            raise SaxoError(404, "InstrumentNotFound", "Strumento sconosciuto")
                        return self._send(200, {"Uic": int(hit.group(1)), "AssetType": hit.group(2), **inst})
                    if name == "infoprice":
                        return self._send(200, engine.quote(int(q["Uic"])))
                    if name == "precheck":
                        return self._send(200, engine.precheck(body))
                    if name == "place":
                        return self._send(200, engine.place(body))
                    if name == "cancel":
                        engine.cancel(hit.group(1).split(","))
                        return self._send(200, {"Orders": [{"OrderId": i} for i in hit.group(1).split(",")]})
                    if name == "orders":
                        return self._send(200, {"Data": engine.open_orders()})
                    if name == "positions":
                        return self._send(200, {"Data": engine.open_positions()})
                    if name == "balance":
                        return self._send(200, engine.balance())
            except SaxoError as e:
                return self._send(e.status, e.body())

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_DELETE(self):
            self._dispatch("DELETE")

    return Handler


def serve(engine: MockSaxo | None = None, port: int = 0) -> tuple[ThreadingHTTPServer, MockSaxo]:
    """Avvia il gateway finto su 127.0.0.1 in un thread; ``port=0`` sceglie una porta libera."""
    engine = engine or MockSaxo()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, engine
