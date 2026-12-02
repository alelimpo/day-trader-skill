"""Token di approvazione: lega un PASS del validatore a un ordine esatto per pochi secondi.

Il router invia un'entrata solo se riceve un token valido per l'impronta di QUELL'ordine.
La chiave vive solo in memoria nel processo del bridge (nuova a ogni avvio): l'agente non la
vede mai e non puo' fabbricare token. Un ordine modificato ha un'impronta diversa e richiede
un nuovo PASS; un token scaduto o gia' usato e' rifiutato.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import json
import secrets
import time
from decimal import Decimal

DEFAULT_TTL_S = 60


def fingerprint(order) -> str:
    """SHA-256 della forma canonica dell'ordine (campi ordinati, Decimal come stringa)."""
    d = dataclasses.asdict(order) if dataclasses.is_dataclass(order) else dict(order)
    canon = json.dumps(d, sort_keys=True, default=lambda x: str(x) if isinstance(x, Decimal) else x,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


class TokenError(Exception):
    pass


class Approvals:
    def __init__(self, ttl_s: int = DEFAULT_TTL_S, key: bytes | None = None, clock=time.monotonic):
        self._key = key or secrets.token_bytes(32)
        self._ttl = ttl_s
        self._clock = clock
        self._used: set[str] = set()

    def issue(self, fp: str) -> str:
        exp = int(self._clock()) + self._ttl
        nonce = secrets.token_hex(8)
        body = f"{fp}.{exp}.{nonce}"
        mac = hmac.new(self._key, body.encode(), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(body.encode() + b"." + mac).decode()

    def verify(self, token: str, fp: str) -> None:
        """Solleva TokenError se il token non e' valido per ``fp``; lo consuma se valido."""
        try:
            raw = base64.urlsafe_b64decode(token.encode())
            body_b, sep, mac = raw[:-33], raw[-33:-32], raw[-32:]  # l'HMAC e' 32 byte e puo' contenere "."
            if sep != b".":
                raise ValueError("separatore mancante")
            tfp, exp, _nonce = body_b.decode().split(".")
        except Exception as e:  # noqa: BLE001 - qualsiasi malformazione e' un rifiuto
            raise TokenError("token malformato") from e
        good = hmac.new(self._key, body_b, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, good):
            raise TokenError("firma non valida")
        if tfp != fp:
            raise TokenError("il token appartiene a un altro ordine")
        if int(exp) < self._clock():
            raise TokenError("token scaduto: rieseguire il validatore")
        if token in self._used:
            raise TokenError("token gia' usato")
        self._used.add(token)
