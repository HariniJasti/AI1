"""Canonical serialisation and content hashing.

Every hash in TDES is computed from a *canonical* byte representation so that
the same logical object always produces the same digest, on any machine, in any
process, in any Python version.  Rules:

* JSON is dumped with ``sort_keys=True``, no whitespace, ``ensure_ascii=True``.
* Floats are never hashed directly (they are formatted with ``repr`` inside the
  canonical JSON, which is exact round-trip for IEEE-754 doubles in CPython).
* Arrays of integers are hashed from their little-endian ``int32`` buffer.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

import numpy as np

HASH_ALGO = "sha256"
EMPTY_CHAIN = "0" * 64


def canonical_json(obj: Any) -> bytes:
    """Deterministic JSON encoding used for every structural hash."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj))


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_tokens(tokens: Iterable[int]) -> str:
    """Hash a token sequence via its int32 little-endian buffer."""
    arr = np.asarray(list(tokens), dtype="<i4")
    return sha256_bytes(arr.tobytes())


def sha256_array(arr: np.ndarray) -> str:
    """Hash a numpy array including its shape and dtype."""
    a = np.ascontiguousarray(arr)
    header = canonical_json({"shape": list(a.shape), "dtype": str(a.dtype)})
    return sha256_bytes(header + a.tobytes())


def chain_hash(prev_hash: str, payload: Any) -> str:
    """Link a ledger record to its predecessor (tamper-evident chain)."""
    return sha256_bytes(prev_hash.encode("ascii") + b"|" + canonical_json(payload))


def short(h: str, n: int = 12) -> str:
    return h[:n]
