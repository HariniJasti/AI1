"""Shared fixtures.

Most tests run against a *synthetic* corpus built in a temp directory: a handful
of shards with hand-chosen token contents, so an invariant that fails points at
the code rather than at the data.  A few integration tests run against the real
artifacts produced by ``python run_demo.py`` and skip when those are absent.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tdes import config as C                                        # noqa: E402
from tdes.manifest import (MANIFEST_SCHEMA, SHARD_DTYPE, DocRecord,  # noqa: E402
                           ManifestIndex, ShardManifest)
from tdes.shards import ShardStore                                   # noqa: E402
from tdes.tokenizer import BOS_ID, EOS_ID                            # noqa: E402
from tdes.util.hashing import sha256_file                            # noqa: E402

TINY_SEQ_LEN = 32
TOKENIZER_HASH = "t" * 64


def _doc_tokens(seed: int, n_body: int) -> list[int]:
    """A document: BOS, a deterministic body, EOS."""
    rng = np.random.default_rng(seed)
    body = rng.integers(300, 900, size=n_body).tolist()
    return [BOS_ID] + body + [EOS_ID]


def _make_shard(shard_dir: pathlib.Path, shard_id: str, lane: str, split: str,
                docs: list[tuple[str, list[int], int]],
                tokenizer_hash: str = TOKENIZER_HASH) -> ShardManifest:
    flat: list[int] = []
    recs: list[DocRecord] = []
    cur = 0
    for doc_id, ids, prompt in docs:
        flat.extend(ids)
        recs.append(DocRecord(doc_id, f"synthetic/{lane}", "original",
                              f"{doc_id}-hash".ljust(64, "0"), cur, cur + len(ids), prompt))
        cur += len(ids)
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_dir / f"{shard_id}.bin"
    arr = np.asarray(flat, dtype=SHARD_DTYPE)
    if path.exists():
        path.chmod(0o644)
    arr.tofile(path)
    path.chmod(0o444)
    return ShardManifest(
        schema=MANIFEST_SCHEMA, shard_id=shard_id, lane=lane, split=split,
        shard_file=path.name, dtype=SHARD_DTYPE, n_tokens=int(arr.size), n_docs=len(recs),
        tokenizer_version="tdes-bbpe-1", tokenizer_hash=tokenizer_hash,
        data_sha256=sha256_file(path), docs=recs, sealed=True)


@pytest.fixture
def shard_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    return tmp_path / "shards"


@pytest.fixture
def tiny_index(shard_dir: pathlib.Path) -> ManifestIndex:
    """Four training lanes plus a held-out shard, with known shapes.

    * prose    - two long documents that must be split across sequences
    * code     - one long document
    * docs     - many short documents that must bin-pack several per sequence
    * instruct - prompt/response pairs, prompt length recorded
    * prose-eval-000 - held out; must never be admissible
    """
    shards = [
        _make_shard(shard_dir, "prose-base-000", "prose", "train", [
            ("prose-a", _doc_tokens(1, 70), 0),
            ("prose-b", _doc_tokens(2, 90), 0),
        ]),
        _make_shard(shard_dir, "code-base-000", "code", "train", [
            ("code-a", _doc_tokens(3, 120), 0),
        ]),
        _make_shard(shard_dir, "docs-base-000", "docs", "train", [
            (f"docs-{i}", _doc_tokens(10 + i, 8 + i), 0) for i in range(9)
        ]),
        _make_shard(shard_dir, "instruct-base-000", "instruct", "train", [
            ("instruct-a", _doc_tokens(30, 20), 7),
            ("instruct-b", _doc_tokens(31, 26), 11),
            ("instruct-c", _doc_tokens(32, 40), 5),
        ]),
        _make_shard(shard_dir, "prose-eval-000", "prose", "eval", [
            ("prose-held", _doc_tokens(99, 50), 0),
        ]),
    ]
    return ManifestIndex(tokenizer_hash=TOKENIZER_HASH, tokenizer_version="tdes-bbpe-1",
                         shards=shards, corpus_stats={"synthetic": True})


@pytest.fixture
def tiny_store(tiny_index: ManifestIndex, shard_dir: pathlib.Path) -> ShardStore:
    return ShardStore(tiny_index, shard_dir, deep=True)


@pytest.fixture
def train_lane_shards() -> dict:
    return {"prose": ["prose-base-000"], "code": ["code-base-000"],
            "docs": ["docs-base-000"], "instruct": ["instruct-base-000"]}


# --------------------------------------------------------------------------- #
# integration fixtures: the real run's artifacts
# --------------------------------------------------------------------------- #

ARTIFACTS_PRESENT = (C.ARTIFACTS / "evidence.json").exists()
needs_artifacts = pytest.mark.skipif(
    not ARTIFACTS_PRESENT,
    reason="run `python run_demo.py` first; these tests audit the real artifacts")
