"""Counter-based, seekable determinism primitives.

The entire data path is a *pure function* of ``(master_seed, step)``.  Nothing
in the sampler depends on accumulated generator state, which is what makes
resume, replay and fork exact rather than approximate.

Two primitives are enough:

``derive(seed, *labels)``
    A 64-bit value derived by hashing the seed together with string labels.
    Used to seed anything that needs a stable, named source of randomness.

``StatelessPermutation``
    An O(1)-seekable bijection on ``range(n)``.  Implemented as an affine
    (multiplicative) permutation ``k -> (a*k + b) mod n`` with ``gcd(a, n) == 1``
    composed with a bit-mixing round, then rejection-mapped back into range.
    Because ``a`` is coprime with ``n`` the affine map is a full-cycle
    permutation, so every index appears exactly once per epoch -- the property
    the consumption audit relies on ("no document consumed twice in an epoch").
"""

from __future__ import annotations

import hashlib
from math import gcd


def derive(seed: int, *labels: object) -> int:
    """Derive a stable 64-bit integer from a seed plus string labels."""
    payload = str(int(seed)).encode() + b"|" + b"|".join(str(x).encode() for x in labels)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def derive_unit(seed: int, *labels: object) -> float:
    """Derive a deterministic float in [0, 1)."""
    return derive(seed, *labels) / 2**64


class StatelessPermutation:
    """Seekable permutation of ``range(n)``: ``perm(k)`` costs O(1)."""

    __slots__ = ("n", "_a", "_b", "_m")

    def __init__(self, n: int, seed: int, *labels: object):
        if n <= 0:
            raise ValueError("permutation domain must be positive")
        self.n = n
        h = derive(seed, "perm", n, *labels)
        # multiplier coprime with n, in [1, n)
        a = (h % max(n - 1, 1)) + 1
        while gcd(a, n) != 1:
            a = (a + 1) % n or 1
        self._a = a
        self._b = (h >> 17) % n
        self._m = (h >> 33) | 1  # odd multiplier for the mixing round

    def __call__(self, k: int) -> int:
        if not 0 <= k < self.n:
            raise IndexError(f"index {k} outside permutation domain {self.n}")
        # mixing round: another full-cycle affine map keeps the result a bijection
        x = (k * self._a + self._b) % self.n
        x = (x * (self._m % self.n or 1)) % self.n if gcd(self._m % self.n or 1, self.n) == 1 else x
        return x

    def __len__(self) -> int:
        return self.n
