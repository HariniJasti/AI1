"""Packing policies, sequence plans, and batch materialisation.

A **sequence plan** is a precomputed, deterministic list of sequence
specifications for one lane.  Computing it up front (rather than streaming it)
is what makes the sampler O(1)-seekable: replay and resume can jump straight to
sequence *k* of a lane without replaying the packer.

Three policies, one per data shape:

``concat_split``
    Documents are concatenated into one lane stream and cut at ``seq_len``.
    No padding.  Document boundaries survive as segments, so attention is
    block-diagonal; the document-relative offset of a cut is preserved in the
    segment's ``pos_offset`` for provenance.

``bin_pack``
    Whole short documents are greedily packed until the next one would not fit;
    the remainder is padded.  Documents are never split.

``single_pad``
    Exactly one document per sequence, the rest padded.  Used for instruction
    data, where the prompt prefix must be excluded from the loss.

**Invariants enforced at materialisation time** (and asserted in the tests):

* a token never attends across a segment boundary or to a pad position;
* position ids restart at zero at every segment boundary and increase by one
  (a segment is an attention block, so its first token is position zero);
* the loss mask is zero on pad, on the first token of every segment (nothing
  precedes it to predict from), and on every prompt token.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Sequence

import numpy as np

from . import config as C
from .manifest import ManifestIndex
from .tokenizer import PAD_ID
from .util.hashing import canonical_json, sha256_bytes
from .util.rng import StatelessPermutation

PLAN_SCHEMA = "tdes-packing-plan-1"
MIN_TAIL = 4          # close a concat window rather than emit a stub shorter than this


@dataclasses.dataclass(frozen=True)
class Segment:
    shard_id: str
    doc_id: str
    tok_start: int          # absolute offset inside the shard
    tok_end: int            # exclusive
    pos_offset: int         # position of tok_start within its document
    prompt_tokens: int      # doc-relative; positions below this carry no loss
    truncated: bool = False

    @property
    def n_tokens(self) -> int:
        return self.tok_end - self.tok_start


@dataclasses.dataclass(frozen=True)
class SequenceSpec:
    lane: str
    policy: str
    segments: tuple[Segment, ...]

    @property
    def n_tokens(self) -> int:
        return sum(s.n_tokens for s in self.segments)

    def spans(self) -> list[dict]:
        return [{"shard_id": s.shard_id, "doc_id": s.doc_id,
                 "tok_start": s.tok_start, "tok_end": s.tok_end,
                 "pos_offset": s.pos_offset, "truncated": s.truncated}
                for s in self.segments]


# --------------------------------------------------------------------------- #
# plan construction
# --------------------------------------------------------------------------- #


def _lane_docs(index: ManifestIndex, shard_ids: Sequence[str]) -> list[tuple]:
    """``(shard_id, doc_idx, DocRecord)`` in a stable order."""
    out = []
    for sid in sorted(shard_ids):
        m = index.by_id(sid)
        for di, rec in enumerate(m.docs):
            out.append((sid, di, rec))
    return out


def _concat_split(index, shard_ids, lane, seq_len) -> list[SequenceSpec]:
    seqs: list[SequenceSpec] = []
    cur: list[Segment] = []
    cap = seq_len
    for sid, _di, rec in _lane_docs(index, shard_ids):
        off = 0
        dlen = rec.n_tokens
        while off < dlen:
            take = min(cap, dlen - off)
            cur.append(Segment(sid, rec.doc_id, rec.tok_start + off,
                               rec.tok_start + off + take, off, rec.prompt_tokens))
            off += take
            cap -= take
            if cap == 0:
                seqs.append(SequenceSpec(lane, "concat_split", tuple(cur)))
                cur, cap = [], seq_len
        if 0 < cap < MIN_TAIL:                 # avoid emitting a stub segment
            seqs.append(SequenceSpec(lane, "concat_split", tuple(cur)))
            cur, cap = [], seq_len
    return seqs


def _bin_pack(index, shard_ids, lane, seq_len, seed) -> list[SequenceSpec]:
    docs = _lane_docs(index, shard_ids)
    perm = StatelessPermutation(len(docs), seed, "bin_pack", lane)
    ordered = [docs[perm(i)] for i in range(len(docs))]

    seqs: list[SequenceSpec] = []
    cur: list[Segment] = []
    cap = seq_len
    for sid, _di, rec in ordered:
        dlen = rec.n_tokens
        if dlen > seq_len:                      # oversized: own sequence, truncated
            if cur:
                seqs.append(SequenceSpec(lane, "bin_pack", tuple(cur)))
                cur, cap = [], seq_len
            seqs.append(SequenceSpec(lane, "bin_pack", (
                Segment(sid, rec.doc_id, rec.tok_start, rec.tok_start + seq_len, 0,
                        rec.prompt_tokens, truncated=True),)))
            continue
        if dlen > cap:
            seqs.append(SequenceSpec(lane, "bin_pack", tuple(cur)))
            cur, cap = [], seq_len
        cur.append(Segment(sid, rec.doc_id, rec.tok_start, rec.tok_end, 0, rec.prompt_tokens))
        cap -= dlen
    if cur:
        seqs.append(SequenceSpec(lane, "bin_pack", tuple(cur)))
    return seqs


def _single_pad(index, shard_ids, lane, seq_len) -> list[SequenceSpec]:
    seqs: list[SequenceSpec] = []
    for sid, _di, rec in _lane_docs(index, shard_ids):
        if rec.prompt_tokens >= min(rec.n_tokens, seq_len) - 1:
            continue                            # no loss-bearing tokens would survive
        take = min(rec.n_tokens, seq_len)
        seqs.append(SequenceSpec(lane, "single_pad", (
            Segment(sid, rec.doc_id, rec.tok_start, rec.tok_start + take, 0,
                    rec.prompt_tokens, truncated=take < rec.n_tokens),)))
    return seqs


@dataclasses.dataclass
class LanePlan:
    lane: str
    policy: str
    seq_len: int
    shard_ids: list[str]
    sequences: list[SequenceSpec]
    plan_hash: str = ""

    def __len__(self) -> int:
        return len(self.sequences)

    # -- serialisation ------------------------------------------------------- #
    def body(self) -> dict:
        sidx = {s: i for i, s in enumerate(self.shard_ids)}
        return {
            "schema": PLAN_SCHEMA,
            "lane": self.lane,
            "policy": self.policy,
            "seq_len": self.seq_len,
            "shard_ids": self.shard_ids,
            "n_sequences": len(self.sequences),
            "sequences": [
                [[sidx[g.shard_id], g.tok_start, g.tok_end, g.pos_offset,
                  g.prompt_tokens, int(g.truncated)] for g in sq.segments]
                for sq in self.sequences
            ],
        }

    def compute_hash(self) -> str:
        return sha256_bytes(canonical_json(self.body()))

    def write(self, out_dir: pathlib.Path) -> pathlib.Path:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.plan_hash = self.compute_hash()
        d = self.body()
        d["plan_hash"] = self.plan_hash
        path = out_dir / f"packing_plan_{self.lane}.json"
        path.write_text(json.dumps(d, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        return path

    @staticmethod
    def read(path: pathlib.Path, index: ManifestIndex) -> "LanePlan":
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        shard_ids = d["shard_ids"]
        seqs = []
        for raw in d["sequences"]:
            segs = []
            for si, start, end, pos_off, prompt, trunc in raw:
                sid = shard_ids[si]
                doc_id = _resolve_doc_id(index, sid, start)
                segs.append(Segment(sid, doc_id, start, end, pos_off, prompt, bool(trunc)))
            seqs.append(SequenceSpec(d["lane"], d["policy"], tuple(segs)))
        plan = LanePlan(d["lane"], d["policy"], d["seq_len"], shard_ids, seqs,
                        d.get("plan_hash", ""))
        if plan.plan_hash and plan.plan_hash != plan.compute_hash():
            raise ValueError(f"packing plan for lane {d['lane']} was modified")
        return plan

    # -- statistics ----------------------------------------------------------- #
    def stats(self) -> dict:
        toks = np.array([s.n_tokens for s in self.sequences], dtype=np.int64)
        segs = np.array([len(s.segments) for s in self.sequences], dtype=np.int64)
        return {
            "lane": self.lane,
            "policy": self.policy,
            "n_sequences": int(toks.size),
            "n_tokens": int(toks.sum()),
            "capacity": int(toks.size * self.seq_len),
            "fill_ratio": float(toks.sum() / max(1, toks.size * self.seq_len)),
            "mean_segments_per_sequence": float(segs.mean()) if segs.size else 0.0,
            "n_truncated_segments": int(sum(1 for s in self.sequences
                                            for g in s.segments if g.truncated)),
            "plan_hash": self.plan_hash or self.compute_hash(),
        }


def _resolve_doc_id(index: ManifestIndex, shard_id: str, tok_start: int) -> str:
    m = index.by_id(shard_id)
    lo, hi = 0, len(m.docs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        rec = m.docs[mid]
        if tok_start < rec.tok_start:
            hi = mid - 1
        elif tok_start >= rec.tok_end:
            lo = mid + 1
        else:
            return rec.doc_id
    raise KeyError(f"{shard_id}: no document contains token offset {tok_start}")


def build_lane_plan(index: ManifestIndex, lane: str, shard_ids: Sequence[str],
                    *, seq_len: int = C.SEQ_LEN, seed: int = C.MASTER_SEED) -> LanePlan:
    policy = C.LANE_BY_NAME[lane].packing_policy
    ids = sorted(shard_ids)
    if policy == "concat_split":
        seqs = _concat_split(index, ids, lane, seq_len)
    elif policy == "bin_pack":
        seqs = _bin_pack(index, ids, lane, seq_len, seed)
    elif policy == "single_pad":
        seqs = _single_pad(index, ids, lane, seq_len)
    else:
        raise ValueError(f"unknown packing policy {policy!r}")
    if not seqs:
        raise ValueError(f"lane {lane!r} produced an empty packing plan")
    plan = LanePlan(lane, policy, seq_len, ids, seqs)
    plan.plan_hash = plan.compute_hash()
    return plan


# --------------------------------------------------------------------------- #
# materialisation
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class MaterialisedBatch:
    input_ids: np.ndarray        # (B, T) int64
    segment_ids: np.ndarray      # (B, T) int32, -1 on padding
    position_ids: np.ndarray     # (B, T) int64
    loss_mask: np.ndarray        # (B, T) uint8, 1 where the token is a loss target
    attention_mask: np.ndarray   # (B, T, T) bool, True where attention is allowed
    lanes: list[str]
    specs: list[SequenceSpec]

    @property
    def shape(self) -> tuple[int, int]:
        return self.input_ids.shape          # type: ignore[return-value]

    def stats(self) -> dict:
        b, t = self.input_ids.shape
        real = int((self.segment_ids >= 0).sum())
        loss = int(self.loss_mask.sum())
        return {
            "n_sequences": b,
            "seq_len": t,
            "total_slots": b * t,
            "real_tokens": real,
            "pad_tokens": b * t - real,
            "loss_bearing_tokens": loss,
            "packing_utilization": real / (b * t),
            "loss_token_ratio": loss / (b * t),
        }

    def content_hash(self) -> str:
        parts = [self.input_ids.astype("<i4").tobytes(),
                 self.segment_ids.astype("<i4").tobytes(),
                 self.position_ids.astype("<i4").tobytes(),
                 self.loss_mask.astype("u1").tobytes()]
        return sha256_bytes(b"|".join(parts))


def materialize(specs: Sequence[SequenceSpec], store, *, seq_len: int = C.SEQ_LEN
                ) -> MaterialisedBatch:
    b = len(specs)
    ids = np.full((b, seq_len), PAD_ID, dtype=np.int64)
    seg = np.full((b, seq_len), -1, dtype=np.int32)
    pos = np.zeros((b, seq_len), dtype=np.int64)
    loss = np.zeros((b, seq_len), dtype=np.uint8)

    for r, spec in enumerate(specs):
        cursor = 0
        for k, g in enumerate(spec.segments):
            n = g.n_tokens
            if cursor + n > seq_len:
                raise ValueError(f"sequence overflows seq_len: {cursor + n} > {seq_len}")
            tok = store.tokens(g.shard_id, g.tok_start, g.tok_end)
            sl = slice(cursor, cursor + n)
            ids[r, sl] = tok
            seg[r, sl] = k
            # document-relative position: used for the prompt mask and provenance
            doc_pos = g.pos_offset + np.arange(n, dtype=np.int64)
            # what the model sees: position within the attention block, restarting
            # at every segment boundary (a segment cannot attend outside itself)
            pos[r, sl] = np.arange(n, dtype=np.int64)
            # a token is a loss target iff it has a predecessor in the same
            # segment and it is not part of a masked prompt prefix
            m = np.ones(n, dtype=np.uint8)
            m[0] = 0                                    # nothing precedes it
            m[doc_pos < g.prompt_tokens] = 0            # prompt prefix
            loss[r, sl] = m
            cursor += n

    # block-diagonal causal attention; padding attends to nothing and is attended by nothing
    same = seg[:, :, None] == seg[:, None, :]
    valid = (seg >= 0)[:, :, None] & (seg >= 0)[:, None, :]
    causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))[None, :, :]
    attn = same & valid & causal
    # keep every row non-degenerate: a pad row attends to itself only, so softmax is defined
    diag = np.arange(seq_len)
    attn[:, diag, diag] = True

    return MaterialisedBatch(ids, seg, pos, loss, attn,
                             [s.lane for s in specs], list(specs))
