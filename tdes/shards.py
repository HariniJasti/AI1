"""Documents -> immutable tokenised shards + manifests.

Shards are written once and then *sealed* (mode 0444).  Nothing in the running
system ever opens a shard for writing; rebuilding requires deleting the shard
directory, which is what ``run_demo.py`` does at the start of a clean run.

Every document is stored as ``[BOS] <prompt tokens> <body tokens> [EOS]`` and
its exact span is recorded in the manifest, so any token in any batch can be
traced back to the document and byte range it came from.

Four kinds of shard are produced:

``base``  - the established corpus; admitted without review.
``cand``  - candidate data; must be admitted by OPUS before it can be consumed.
``hold``  - val / eval; structurally excluded from training by the firewall.
``stale`` - a candidate built with a *different* tokenizer, present so that the
            tokenizer-integrity rejection path is exercised by a real input.
"""

from __future__ import annotations

import dataclasses
import pathlib
import shutil
import stat
from typing import Sequence

import numpy as np

from . import config as C
from .corpus import Document
from .manifest import (MANIFEST_SCHEMA, SHARD_DTYPE, DocRecord, ManifestIndex,
                       ShardManifest)
from .tokenizer import BOS_ID, EOS_ID, Tokenizer
from .util.hashing import sha256_file
from .util.rng import derive_unit

CANDIDATE_FRACTION = 0.25          # of train documents, held back for OPUS review


@dataclasses.dataclass(frozen=True)
class TokenizedDoc:
    doc: Document
    ids: list[int]
    prompt_tokens: int


def tokenize_documents(tok: Tokenizer, docs: Sequence[Document]) -> list[TokenizedDoc]:
    out: list[TokenizedDoc] = []
    for d in docs:
        if d.prompt_chars:
            prompt_ids = tok.encode(d.text[: d.prompt_chars])
            body_ids = tok.encode(d.text[d.prompt_chars:])
            ids = [BOS_ID] + prompt_ids + body_ids + [EOS_ID]
            prompt_tokens = 1 + len(prompt_ids)
        else:
            ids = [BOS_ID] + tok.encode(d.text) + [EOS_ID]
            prompt_tokens = 0
        out.append(TokenizedDoc(d, ids, prompt_tokens))
    return out


def _write_shard(shard_dir: pathlib.Path, shard_id: str, lane: str, split: str,
                 tds: Sequence[TokenizedDoc], tokenizer_hash: str,
                 tokenizer_version: str) -> ShardManifest:
    shard_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{shard_id}.bin"
    path = shard_dir / fname

    flat: list[int] = []
    records: list[DocRecord] = []
    cursor = 0
    for td in tds:
        flat.extend(td.ids)
        records.append(DocRecord(
            doc_id=td.doc.doc_id,
            source=td.doc.source,
            provenance=td.doc.provenance,
            content_sha256=td.doc.content_sha256,
            tok_start=cursor,
            tok_end=cursor + len(td.ids),
            prompt_tokens=td.prompt_tokens,
        ))
        cursor += len(td.ids)

    arr = np.asarray(flat, dtype=SHARD_DTYPE)
    if path.exists():                       # sealed shards are read-only; unseal to replace
        path.chmod(0o644)
    arr.tofile(path)
    path.chmod(0o444)                        # seal

    return ShardManifest(
        schema=MANIFEST_SCHEMA,
        shard_id=shard_id,
        lane=lane,
        split=split,
        shard_file=fname,
        dtype=SHARD_DTYPE,
        n_tokens=int(arr.size),
        n_docs=len(records),
        tokenizer_version=tokenizer_version,
        tokenizer_hash=tokenizer_hash,
        data_sha256=sha256_file(path),
        docs=records,
        sealed=True,
    )


def _chunk(seq: Sequence, n_chunks: int) -> list[list]:
    n_chunks = max(1, min(n_chunks, len(seq)))
    size = -(-len(seq) // n_chunks)
    return [list(seq[i:i + size]) for i in range(0, len(seq), size)]


def is_candidate(doc: Document) -> bool:
    return (doc.split == "train"
            and derive_unit(C.MASTER_SEED, "pool", doc.doc_id) < CANDIDATE_FRACTION)


def build_shards(docs: Sequence[Document], tok: Tokenizer, *, stale_tok: Tokenizer | None,
                 stale_docs: Sequence[Document], contaminants: Sequence[Document],
                 shard_dir: pathlib.Path, log=None) -> tuple[ManifestIndex, list[str]]:
    """Build every shard and return ``(index, candidate_shard_ids)``."""
    shard_dir = pathlib.Path(shard_dir)
    if shard_dir.exists():
        for p in shard_dir.glob("*.bin"):
            p.chmod(0o644)
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    tok_hash = tok.content_hash
    manifests: list[ShardManifest] = []
    candidate_ids: list[str] = []

    for lane in C.LANE_NAMES:
        lane_docs = [d for d in docs if d.lane == lane]

        base = [d for d in lane_docs if d.split == "train" and not is_candidate(d)]
        cand = [d for d in lane_docs if d.split == "train" and is_candidate(d)]

        for role, group, split in (("base", base, "train"), ("cand", cand, "train")):
            if not group:
                continue
            n_chunks = 4 if role == "base" else min(8, max(2, len(group) // 8))
            for i, part in enumerate(_chunk(group, n_chunks)):
                sid = f"{lane}-{role}-{i:03d}"
                m = _write_shard(shard_dir, sid, lane, split,
                                 tokenize_documents(tok, part), tok_hash, tok.to_dict()["version"])
                manifests.append(m)
                if role == "cand":
                    candidate_ids.append(sid)

        for split in ("val", "eval"):
            group = [d for d in lane_docs if d.split == split]
            if not group:
                continue
            sid = f"{lane}-{split}-000"
            manifests.append(_write_shard(shard_dir, sid, lane, split,
                                          tokenize_documents(tok, group), tok_hash,
                                          tok.to_dict()["version"]))

    # contaminated candidates: verbatim eval copies wearing a train label
    if contaminants:
        by_lane: dict[str, list[Document]] = {}
        for d in contaminants:
            by_lane.setdefault(d.lane, []).append(d)
        for lane, group in sorted(by_lane.items()):
            sid = f"{lane}-cand-contaminated"
            manifests.append(_write_shard(shard_dir, sid, lane, "train",
                                          tokenize_documents(tok, group), tok_hash,
                                          tok.to_dict()["version"]))
            candidate_ids.append(sid)

    # a candidate built with a superseded tokenizer
    if stale_tok is not None and stale_docs:
        lane = stale_docs[0].lane
        sid = f"{lane}-cand-stale-tokenizer"
        manifests.append(_write_shard(shard_dir, sid, lane, "train",
                                      tokenize_documents(stale_tok, stale_docs),
                                      stale_tok.content_hash, stale_tok.to_dict()["version"]))
        candidate_ids.append(sid)

    from .corpus import corpus_stats
    index = ManifestIndex(
        tokenizer_hash=tok_hash,
        tokenizer_version=tok.to_dict()["version"],
        shards=manifests,
        corpus_stats=corpus_stats(list(docs)),
    )

    if log is not None:
        for m in sorted(manifests, key=lambda m: m.shard_id):
            log.info("shard_created", shard=m.shard_id, lane=m.lane, split=m.split,
                     docs=m.n_docs, tokens=m.n_tokens, sha=m.data_sha256[:12], sealed=True)
    return index, sorted(candidate_ids)


def assert_sealed(shard_dir: pathlib.Path) -> list[str]:
    """Return the ids of any shard file that still carries a write bit.

    Checked from the inode mode rather than :func:`os.access`, because a process
    running as root is reported as having write access to everything.
    """
    bad = []
    for p in sorted(pathlib.Path(shard_dir).glob("*.bin")):
        if stat.S_IMODE(p.stat().st_mode) & 0o222:
            bad.append(p.stem)
    return bad


class ShardStore:
    """Read-only, memory-mapped access to validated shards.

    Every shard is validated (deep on first construction) before a single token
    can be read through this object, so no code path can consume bytes whose
    hash was never checked.
    """

    def __init__(self, index: ManifestIndex, shard_dir: pathlib.Path, *, deep: bool = True):
        self.index = index
        self.dir = pathlib.Path(shard_dir)
        self.report = index.validate_all(self.dir, deep=deep)
        self._maps: dict[str, np.ndarray] = {}

    def array(self, shard_id: str) -> np.ndarray:
        arr = self._maps.get(shard_id)
        if arr is None:
            m = self.index.by_id(shard_id)
            arr = np.memmap(self.dir / m.shard_file, dtype=m.dtype, mode="r")
            self._maps[shard_id] = arr
        return arr

    def tokens(self, shard_id: str, start: int, end: int) -> np.ndarray:
        return np.asarray(self.array(shard_id)[start:end], dtype=np.int64)
