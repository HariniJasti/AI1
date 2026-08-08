"""Byte-level BPE tokenizer -- trained once, then frozen and content-hashed.

Design decisions that matter for the data system:

1. **Trained on the train split only.**  The tokenizer is part of the model's
   inductive state, so fitting merges on held-out text is a leak.  The training
   document set is recorded in the tokenizer artifact and audited.

2. **Frozen and hashed.**  ``tokenizer_hash`` is the SHA-256 of the canonical
   serialisation of the artifact.  Every shard manifest records the hash that
   produced it and every load re-verifies it, so a tokenizer change can never
   silently invalidate existing shards.

3. **Deterministic training.**  Merge selection breaks ties on the pair itself,
   never on dict iteration order, so the same corpus always yields byte-identical
   merges.

Special token ids are fixed at the bottom of the vocabulary so they never move
when the merge count changes.
"""

from __future__ import annotations

import heapq
import json
import pathlib
import re
from collections import defaultdict
from typing import Iterable, Sequence

from .util.hashing import canonical_json, sha256_bytes

PAD_ID, BOS_ID, EOS_ID, SEP_ID = 0, 1, 2, 3
SPECIALS = {"<|pad|>": PAD_ID, "<|bos|>": BOS_ID, "<|eos|>": EOS_ID, "<|sep|>": SEP_ID}
N_SPECIAL = len(SPECIALS)
BYTE_BASE = N_SPECIAL                      # byte b -> id BYTE_BASE + b

# GPT-2 style pre-tokenisation: keeps whitespace attached to the following word
PRETOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+""")

TOKENIZER_VERSION = "tdes-bbpe-1"


class Tokenizer:
    """Frozen byte-level BPE."""

    def __init__(self, merges: Sequence[tuple[int, int]], train_manifest: dict):
        self.merges: list[tuple[int, int]] = [tuple(m) for m in merges]  # type: ignore[misc]
        self.train_manifest = train_manifest
        self.ranks: dict[tuple[int, int], int] = {p: i for i, p in enumerate(self.merges)}
        self.vocab: list[bytes] = self._build_vocab()
        self._cache: dict[str, list[int]] = {}

    # -- construction ---------------------------------------------------- #
    def _build_vocab(self) -> list[bytes]:
        vocab: list[bytes] = [tok.encode() for tok in
                              sorted(SPECIALS, key=lambda k: SPECIALS[k])]
        vocab += [bytes([b]) for b in range(256)]
        for a, b in self.merges:
            vocab.append(vocab[a] + vocab[b])
        return vocab

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # -- serialisation --------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "version": TOKENIZER_VERSION,
            "pretoken_pattern": PRETOKEN_RE.pattern,
            "specials": SPECIALS,
            "byte_base": BYTE_BASE,
            "n_merges": len(self.merges),
            "merges": [list(m) for m in self.merges],
            "vocab_size": self.vocab_size,
            "train_manifest": self.train_manifest,
        }

    @property
    def content_hash(self) -> str:
        return sha256_bytes(canonical_json(self.to_dict()))

    def save(self, path: pathlib.Path) -> str:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canonical_json(self.to_dict()))
        return self.content_hash

    @classmethod
    def load(cls, path: pathlib.Path, expect_hash: str | None = None) -> "Tokenizer":
        raw = pathlib.Path(path).read_bytes()
        blob = json.loads(raw)
        if blob.get("version") != TOKENIZER_VERSION:
            raise ValueError(f"tokenizer version mismatch: {blob.get('version')!r}")
        tok = cls([tuple(m) for m in blob["merges"]], blob["train_manifest"])
        got = tok.content_hash
        if got != sha256_bytes(raw):
            raise ValueError("tokenizer file is not in canonical form (re-serialisation differs)")
        if expect_hash is not None and got != expect_hash:
            raise TokenizerHashMismatch(
                f"tokenizer hash mismatch: expected {expect_hash}, found {got}")
        return tok

    # -- encoding -------------------------------------------------------- #
    def _bpe_word(self, piece: str) -> list[int]:
        hit = self._cache.get(piece)
        if hit is not None:
            return hit
        ids = [BYTE_BASE + b for b in piece.encode("utf-8")]
        while len(ids) > 1:
            best, best_rank, = None, None
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            a, b = ids[best], ids[best + 1]
            new_id = 256 + BYTE_BASE + best_rank  # type: ignore[operator]
            merged, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        if len(self._cache) < 400_000:
            self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for m in PRETOKEN_RE.finditer(text):
            out.extend(self._bpe_word(m.group()))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        buf = bytearray()
        for i in ids:
            if i < N_SPECIAL:
                buf += self.vocab[i]
            else:
                buf += self.vocab[i]
        return buf.decode("utf-8", errors="replace")


class TokenizerHashMismatch(RuntimeError):
    """Raised when a frozen tokenizer does not match the hash a shard was built with."""


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #


def train_bpe(texts: Sequence[str], vocab_size: int, train_manifest: dict) -> Tokenizer:
    """Train byte-level BPE with incremental pair counting.

    Deterministic: the merge chosen at each step is the highest-count pair, with
    ties broken by the pair's own ``(id_a, id_b)`` ordering.
    """
    target_merges = vocab_size - N_SPECIAL - 256
    if target_merges <= 0:
        raise ValueError("vocab_size too small")

    freqs: dict[str, int] = defaultdict(int)
    for text in texts:
        for m in PRETOKEN_RE.finditer(text):
            freqs[m.group()] += 1

    words: list[list[int]] = []
    counts: list[int] = []
    for piece in sorted(freqs):                       # sorted -> deterministic order
        words.append([BYTE_BASE + b for b in piece.encode("utf-8")])
        counts.append(freqs[piece])

    pair_count: dict[tuple[int, int], int] = defaultdict(int)
    pair_where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        c = counts[wi]
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_count[p] += c
            pair_where[p].add(wi)

    heap: list[tuple[int, tuple[int, int]]] = [(-c, p) for p, c in pair_count.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    next_id = BYTE_BASE + 256

    while len(merges) < target_merges and heap:
        neg, pair = heapq.heappop(heap)
        cur = pair_count.get(pair, 0)
        if cur != -neg or cur <= 0:
            continue                                   # stale heap entry
        a, b = pair
        merges.append(pair)
        new_id = next_id
        next_id += 1

        touched = list(pair_where.get(pair, ()))
        for wi in touched:
            w = words[wi]
            c = counts[wi]
            # remove this word's contribution
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_count[p] -= c
                s = pair_where.get(p)
                if s is not None:
                    s.discard(wi)
            # rewrite the word
            out, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            words[wi] = out
            # add the new contribution
            for i in range(len(out) - 1):
                p = (out[i], out[i + 1])
                pair_count[p] += c
                pair_where[p].add(wi)
                heapq.heappush(heap, (-pair_count[p], p))
        pair_count.pop(pair, None)
        pair_where.pop(pair, None)

    return Tokenizer(merges, train_manifest)
