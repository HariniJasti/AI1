"""Evaluation / validation firewall.

Held-out data is kept out of training by three independent mechanisms, each of
which is exercised by a real attempt rather than asserted:

1. **Structural exclusion.**  ``admissible_shards`` only ever returns shards
   whose split is ``train``.  Anything else is dropped and the block is logged.

2. **Content-level contamination scan.**  Every candidate document's content
   hash is compared against the set of held-out content hashes.  The corpus
   deliberately contains verbatim copies of eval documents relabelled as train
   candidates; the scan must find all of them.

3. **Runtime assertion at batch construction.**  Immediately before a batch can
   become loss-bearing, every span in it is checked against the admitted shard
   set.  A violation raises :class:`FirewallViolation` and aborts the run.

Mechanism 3 is the one that actually protects the training loop.  Mechanisms 1
and 2 exist so that a violation is impossible in the first place, and so that
the attempt leaves an auditable record.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable, Sequence

from .manifest import ManifestIndex, ShardManifest

TRAIN_SPLIT = "train"
HOLDOUT_SPLITS = ("val", "eval")


class FirewallViolation(RuntimeError):
    """Raised when held-out data reaches a loss-bearing code path."""


@dataclasses.dataclass
class FirewallReport:
    blocked_shards: list[dict]
    contaminated_docs: list[dict]
    admitted_shard_ids: list[str]
    holdout_shard_ids: list[str]
    n_holdout_content_hashes: int

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class Firewall:
    def __init__(self, index: ManifestIndex, log=None):
        self.index = index
        self.log = log
        self.holdout_ids = index.holdout_shard_ids()
        self.holdout_hashes = index.content_hashes(HOLDOUT_SPLITS)
        self.blocked: list[dict] = []
        self.contaminated: list[dict] = []

    # -- mechanism 1: structural exclusion --------------------------------- #
    def admissible_shards(self, shards: Sequence[ShardManifest]) -> list[ShardManifest]:
        out = []
        for s in shards:
            if s.split != TRAIN_SPLIT:
                rec = {"shard_id": s.shard_id, "split": s.split, "lane": s.lane,
                       "reason": "split_not_train", "n_tokens": s.n_tokens}
                self.blocked.append(rec)
                if self.log:
                    self.log.pas("eval_shard_blocked", **rec)
                continue
            out.append(s)
        return out

    # -- mechanism 2: content contamination scan ---------------------------- #
    def scan_contamination(self, shards: Sequence[ShardManifest]) -> dict[str, list[dict]]:
        """Return ``shard_id -> [offending doc records]`` for train-labelled shards."""
        hits: dict[str, list[dict]] = {}
        for s in shards:
            if s.split != TRAIN_SPLIT:
                continue
            bad = [{"doc_id": r.doc_id, "content_sha256": r.content_sha256,
                    "provenance": r.provenance}
                   for r in s.docs if r.content_sha256 in self.holdout_hashes]
            if bad:
                hits[s.shard_id] = bad
                for b in bad:
                    rec = dict(b, shard_id=s.shard_id, reason="holdout_content_hash_match")
                    self.contaminated.append(rec)
                    if self.log:
                        self.log.pas("eval_contamination_detected", shard=s.shard_id,
                                     doc=b["doc_id"], sha=b["content_sha256"][:12],
                                     provenance=b["provenance"])
        return hits

    # -- mechanism 3: runtime assertion ------------------------------------- #
    def assert_batch_clean(self, shard_ids: Iterable[str], admitted: set[str],
                           *, where: str) -> None:
        for sid in shard_ids:
            if sid in self.holdout_ids:
                raise FirewallViolation(
                    f"{where}: held-out shard {sid!r} reached a loss-bearing batch")
            if sid not in admitted:
                raise FirewallViolation(
                    f"{where}: shard {sid!r} was never admitted by OPUS")

    # -- deliberate probes --------------------------------------------------- #
    def probe_structural(self) -> dict:
        """Try to admit every eval/val shard.  All of them must be refused."""
        holdout = [self.index.by_id(sid) for sid in sorted(self.holdout_ids)]
        before = len(self.blocked)
        survivors = self.admissible_shards(holdout)
        return {"attempted": len(holdout), "blocked": len(self.blocked) - before,
                "survivors": [s.shard_id for s in survivors]}

    def probe_runtime(self, admitted: set[str]) -> dict:
        """Try to build a batch out of a held-out shard.  It must raise."""
        if not self.holdout_ids:
            return {"attempted": 0, "raised": False}
        victim = sorted(self.holdout_ids)[0]
        try:
            self.assert_batch_clean([victim], admitted, where="firewall_probe")
        except FirewallViolation as exc:
            if self.log:
                self.log.pas("eval_shard_blocked_at_batch_time", shard=victim, error=str(exc))
            return {"attempted": 1, "raised": True, "shard_id": victim, "error": str(exc)}
        return {"attempted": 1, "raised": False, "shard_id": victim}

    def report(self, admitted_shard_ids: Iterable[str]) -> FirewallReport:
        return FirewallReport(
            blocked_shards=sorted(self.blocked, key=lambda r: (r["shard_id"], r["reason"])),
            contaminated_docs=sorted(self.contaminated, key=lambda r: r["doc_id"]),
            admitted_shard_ids=sorted(admitted_shard_ids),
            holdout_shard_ids=sorted(self.holdout_ids),
            n_holdout_content_hashes=len(self.holdout_hashes),
        )
