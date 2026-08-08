"""Shard manifests: the contract between tokenised bytes and everything above.

A manifest is the *only* legitimate way to learn what is inside a shard.  It
records, for one immutable shard file:

* the tokenizer identity that produced it (version + content hash),
* the SHA-256 of the shard's raw bytes,
* every document inside it, with its token span and its own content hash,
* the lane and the split.

Two integrity levels are available:

``validate(deep=False)``  - re-hashes the manifest body and checks the shard's
                            size on disk.  Cheap; run on every load.
``validate(deep=True)``   - additionally re-hashes the entire shard file.  Run
                            at least once per execution, and in the tests.

Any mismatch raises; nothing in the system is allowed to read a shard that has
not passed validation.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Iterable, Sequence

import numpy as np

from .util.hashing import canonical_json, sha256_bytes, sha256_file

MANIFEST_SCHEMA = "tdes-shard-manifest-1"
SHARD_DTYPE = "<i4"


class ManifestError(RuntimeError):
    """Raised when a manifest fails validation."""


class ShardIntegrityError(ManifestError):
    """Raised when shard bytes do not match the hash recorded in the manifest."""


@dataclasses.dataclass(frozen=True)
class DocRecord:
    doc_id: str
    source: str
    provenance: str
    content_sha256: str
    tok_start: int          # inclusive, relative to shard start
    tok_end: int            # exclusive
    prompt_tokens: int      # leading tokens that must be loss-masked (instruct)

    @property
    def n_tokens(self) -> int:
        return self.tok_end - self.tok_start

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "DocRecord":
        return DocRecord(**d)


@dataclasses.dataclass
class ShardManifest:
    schema: str
    shard_id: str
    lane: str
    split: str
    shard_file: str                 # path relative to the shard directory
    dtype: str
    n_tokens: int
    n_docs: int
    tokenizer_version: str
    tokenizer_hash: str
    data_sha256: str
    docs: list[DocRecord]
    sealed: bool = True
    manifest_hash: str = ""

    # -- hashing ---------------------------------------------------------- #
    def body(self) -> dict:
        d = {
            "schema": self.schema,
            "shard_id": self.shard_id,
            "lane": self.lane,
            "split": self.split,
            "shard_file": self.shard_file,
            "dtype": self.dtype,
            "n_tokens": self.n_tokens,
            "n_docs": self.n_docs,
            "tokenizer_version": self.tokenizer_version,
            "tokenizer_hash": self.tokenizer_hash,
            "data_sha256": self.data_sha256,
            "sealed": self.sealed,
            "docs": [r.to_dict() for r in self.docs],
        }
        return d

    def compute_hash(self) -> str:
        return sha256_bytes(canonical_json(self.body()))

    def to_dict(self) -> dict:
        d = self.body()
        d["manifest_hash"] = self.manifest_hash or self.compute_hash()
        return d

    @staticmethod
    def from_dict(d: dict) -> "ShardManifest":
        m = ShardManifest(
            schema=d["schema"], shard_id=d["shard_id"], lane=d["lane"], split=d["split"],
            shard_file=d["shard_file"], dtype=d["dtype"], n_tokens=d["n_tokens"],
            n_docs=d["n_docs"], tokenizer_version=d["tokenizer_version"],
            tokenizer_hash=d["tokenizer_hash"], data_sha256=d["data_sha256"],
            docs=[DocRecord.from_dict(r) for r in d["docs"]],
            sealed=d.get("sealed", True), manifest_hash=d.get("manifest_hash", ""),
        )
        return m

    # -- io ---------------------------------------------------------------- #
    def write(self, manifest_dir: pathlib.Path) -> pathlib.Path:
        manifest_dir = pathlib.Path(manifest_dir)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_hash = self.compute_hash()
        path = manifest_dir / f"{self.shard_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True), encoding="utf-8")
        return path

    @staticmethod
    def read(path: pathlib.Path) -> "ShardManifest":
        return ShardManifest.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))

    # -- validation --------------------------------------------------------- #
    def validate(self, shard_dir: pathlib.Path, *, deep: bool = False,
                 expect_tokenizer_hash: str | None = None) -> None:
        if self.schema != MANIFEST_SCHEMA:
            raise ManifestError(f"{self.shard_id}: unknown manifest schema {self.schema!r}")
        recomputed = self.compute_hash()
        if self.manifest_hash and self.manifest_hash != recomputed:
            raise ManifestError(
                f"{self.shard_id}: manifest body was modified "
                f"(recorded {self.manifest_hash[:12]}, recomputed {recomputed[:12]})")
        if expect_tokenizer_hash and self.tokenizer_hash != expect_tokenizer_hash:
            raise ManifestError(
                f"{self.shard_id}: built with tokenizer {self.tokenizer_hash[:12]} "
                f"but the frozen tokenizer is {expect_tokenizer_hash[:12]}")

        path = pathlib.Path(shard_dir) / self.shard_file
        if not path.exists():
            raise ShardIntegrityError(f"{self.shard_id}: shard file missing at {path}")
        expect_bytes = self.n_tokens * np.dtype(self.dtype).itemsize
        actual_bytes = path.stat().st_size
        if actual_bytes != expect_bytes:
            raise ShardIntegrityError(
                f"{self.shard_id}: expected {expect_bytes} bytes, found {actual_bytes}")

        # document spans must tile the shard exactly, in order, without overlap
        cursor = 0
        for rec in self.docs:
            if rec.tok_start != cursor:
                raise ManifestError(
                    f"{self.shard_id}: doc {rec.doc_id} starts at {rec.tok_start}, expected {cursor}")
            if rec.tok_end <= rec.tok_start:
                raise ManifestError(f"{self.shard_id}: doc {rec.doc_id} has non-positive length")
            if rec.prompt_tokens > rec.n_tokens:
                raise ManifestError(f"{self.shard_id}: doc {rec.doc_id} prompt longer than document")
            cursor = rec.tok_end
        if cursor != self.n_tokens:
            raise ManifestError(
                f"{self.shard_id}: documents cover {cursor} tokens, shard holds {self.n_tokens}")

        if deep:
            digest = sha256_file(path)
            if digest != self.data_sha256:
                raise ShardIntegrityError(
                    f"{self.shard_id}: shard bytes changed "
                    f"(recorded {self.data_sha256[:12]}, found {digest[:12]})")

    # -- access -------------------------------------------------------------- #
    def load(self, shard_dir: pathlib.Path) -> np.ndarray:
        path = pathlib.Path(shard_dir) / self.shard_file
        return np.fromfile(path, dtype=self.dtype)


# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class ManifestIndex:
    """All shard manifests, validated, with split-aware accessors."""

    tokenizer_hash: str
    tokenizer_version: str
    shards: list[ShardManifest]
    corpus_stats: dict
    index_hash: str = ""

    # -- build/io ------------------------------------------------------------ #
    def body(self) -> dict:
        return {
            "schema": "tdes-manifest-index-1",
            "tokenizer_hash": self.tokenizer_hash,
            "tokenizer_version": self.tokenizer_version,
            "corpus_stats": self.corpus_stats,
            "shards": [
                {"shard_id": s.shard_id, "lane": s.lane, "split": s.split,
                 "n_tokens": s.n_tokens, "n_docs": s.n_docs,
                 "data_sha256": s.data_sha256,
                 "manifest_hash": s.manifest_hash or s.compute_hash()}
                for s in sorted(self.shards, key=lambda s: s.shard_id)
            ],
        }

    def compute_hash(self) -> str:
        return sha256_bytes(canonical_json(self.body()))

    def write(self, manifest_dir: pathlib.Path) -> pathlib.Path:
        manifest_dir = pathlib.Path(manifest_dir)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        self.index_hash = self.compute_hash()
        d = self.body()
        d["index_hash"] = self.index_hash
        path = manifest_dir / "manifest_index.json"
        path.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
        return path

    @staticmethod
    def load(manifest_dir: pathlib.Path) -> "ManifestIndex":
        manifest_dir = pathlib.Path(manifest_dir)
        idx_blob = json.loads((manifest_dir / "manifest_index.json").read_text(encoding="utf-8"))
        shards = [ShardManifest.read(manifest_dir / f"{e['shard_id']}.json")
                  for e in idx_blob["shards"]]
        idx = ManifestIndex(
            tokenizer_hash=idx_blob["tokenizer_hash"],
            tokenizer_version=idx_blob["tokenizer_version"],
            shards=shards,
            corpus_stats=idx_blob["corpus_stats"],
            index_hash=idx_blob.get("index_hash", ""),
        )
        recomputed = idx.compute_hash()
        if idx.index_hash and idx.index_hash != recomputed:
            raise ManifestError("manifest index hash mismatch: the index was modified")
        # per-shard hashes recorded in the index must match the manifests on disk
        for entry, shard in zip(sorted(idx_blob["shards"], key=lambda e: e["shard_id"]),
                                sorted(shards, key=lambda s: s.shard_id)):
            if entry["manifest_hash"] != shard.compute_hash():
                raise ManifestError(f"{shard.shard_id}: manifest hash differs from index entry")
        return idx

    # -- validation ---------------------------------------------------------- #
    def validate_all(self, shard_dir: pathlib.Path, *, deep: bool = True) -> dict:
        """Structurally validate every shard and report tokenizer deviations.

        A shard built with a *different* tokenizer is not structurally invalid --
        its bytes match its own manifest.  It is a *policy* problem, and policy
        belongs to OPUS, so the deviation is reported here rather than raised.
        Admission of such a shard is what must be impossible, and that is
        enforced in :func:`tdes.system.load_system`.
        """
        mismatched = []
        for s in self.shards:
            s.validate(shard_dir, deep=deep)
            if s.tokenizer_hash != self.tokenizer_hash:
                mismatched.append(s.shard_id)
        return {
            "n_shards": len(self.shards),
            "n_tokens": sum(s.n_tokens for s in self.shards),
            "deep": deep,
            "index_hash": self.index_hash or self.compute_hash(),
            "tokenizer_mismatched_shards": sorted(mismatched),
        }

    # -- accessors ------------------------------------------------------------ #
    def by_id(self, shard_id: str) -> ShardManifest:
        for s in self.shards:
            if s.shard_id == shard_id:
                return s
        raise KeyError(shard_id)

    def select(self, *, lane: str | None = None, split: str | None = None) -> list[ShardManifest]:
        out = [s for s in self.shards
               if (lane is None or s.lane == lane) and (split is None or s.split == split)]
        return sorted(out, key=lambda s: s.shard_id)

    def holdout_shard_ids(self) -> set[str]:
        return {s.shard_id for s in self.shards if s.split in ("val", "eval")}

    def train_shard_ids(self) -> set[str]:
        return {s.shard_id for s in self.shards if s.split == "train"}

    def content_hashes(self, splits: Iterable[str]) -> set[str]:
        want = set(splits)
        return {r.content_sha256 for s in self.shards if s.split in want for r in s.docs}

    def doc_index(self) -> dict:
        """``doc_id -> (shard_id, DocRecord)`` for every document in the corpus."""
        out = {}
        for s in self.shards:
            for r in s.docs:
                out[r.doc_id] = (s.shard_id, r)
        return out


def concat_docs_hash(records: Sequence[DocRecord]) -> str:
    return sha256_bytes(canonical_json([r.content_sha256 for r in records]))
