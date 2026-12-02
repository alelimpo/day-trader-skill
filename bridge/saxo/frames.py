"""Formato binario dei messaggi dello streaming Saxo (WebSocket).

Ogni frame del socket contiene uno o piu' messaggi, uno dopo l'altro:

    8 byte  message id (uint64 little endian)
    2 byte  riservati
    1 byte  lunghezza del reference id (n)
    n byte  reference id (ASCII), es. "prices" o "_heartbeat"
    1 byte  formato del payload (0 = JSON UTF-8)
    4 byte  lunghezza del payload (uint32 little endian)
    m byte  payload

I reference id che iniziano con "_" sono messaggi di controllo: ``_heartbeat``,
``_resetsubscriptions``, ``_disconnect``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass

CONTROL = ("_heartbeat", "_resetsubscriptions", "_disconnect")


@dataclass(frozen=True)
class Message:
    message_id: int
    ref_id: str
    payload: object          # JSON gia' decodificato

    @property
    def is_control(self) -> bool:
        return self.ref_id.startswith("_")


def encode(message_id: int, ref_id: str, payload) -> bytes:
    ref = ref_id.encode("ascii")
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return (struct.pack("<Q", message_id) + b"\x00\x00" + struct.pack("<B", len(ref)) + ref
            + b"\x00" + struct.pack("<I", len(body)) + body)


class FrameError(ValueError):
    pass


def decode(frame: bytes) -> list[Message]:
    out, i, n = [], 0, len(frame)
    while i < n:
        try:
            (mid,) = struct.unpack_from("<Q", frame, i)
            i += 10
            rlen = frame[i]
            i += 1
            ref = frame[i:i + rlen].decode("ascii")
            i += rlen
            fmt = frame[i]
            i += 1
            (size,) = struct.unpack_from("<I", frame, i)
            i += 4
            raw = frame[i:i + size]
            if len(raw) != size:
                raise FrameError("payload troncato")
            i += size
        except (struct.error, IndexError, UnicodeDecodeError) as e:
            raise FrameError("frame malformato") from e
        if fmt != 0:
            raise FrameError(f"formato payload {fmt} non supportato (atteso JSON)")
        out.append(Message(mid, ref, json.loads(raw.decode("utf-8"))))
    return out
