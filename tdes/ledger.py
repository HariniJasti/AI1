"""Append-only, hash-chained ledgers.

Two ledgers record the run:

``consumption.jsonl``
    What was fed to the model.  One record per batch: the exact token spans, the
    lane composition, the packing statistics, the plan hash and the content hash
    of the materialised tensors.

``learning.jsonl``
    What the model did with it.  One record per batch, joined to consumption by
    ``batch_id``: total and per-sequence loss, per-lane loss, loss-bearing token
    count, gradient norm, learning rate and step wall time.

Each record carries ``prev_hash`` and ``record_hash`` where

    record_hash = sha256(prev_hash | canonical_json(payload))

so the ledger is tamper-evident: altering any historical record invalidates
every hash after it, and the checkpoint pins the chain head at a known offset.

Durability: every append is flushed and ``fsync``-ed.  A ``SIGKILL`` can lose at
most the record currently being written, and a partially written final line is
detected and dropped on the next open.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any, Iterable

from .util.hashing import EMPTY_CHAIN, chain_hash


class LedgerError(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: pathlib.Path, name: str):
        self.path = pathlib.Path(path)
        self.name = name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict] = []
        self._torn = 0
        if self.path.exists():
            self._load()
        else:
            self.path.touch()

    # -- io -------------------------------------------------------------- #
    def _load(self) -> None:
        raw = self.path.read_text(encoding="utf-8")
        lines = raw.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        good: list[dict] = []
        for i, line in enumerate(lines):
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1:          # torn final write after a crash
                    self._torn = 1
                    break
                raise LedgerError(f"{self.name}: corrupt record at line {i}")
        self._records = good
        if self._torn:
            self._rewrite(good)

    def _rewrite(self, records: Iterable[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    # -- append ------------------------------------------------------------ #
    def append(self, payload: dict[str, Any]) -> dict:
        prev = self._records[-1]["record_hash"] if self._records else EMPTY_CHAIN
        rec = dict(payload)
        rec["seq"] = len(self._records)
        rec["prev_hash"] = prev
        rec["record_hash"] = chain_hash(prev, rec)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._records.append(rec)
        return rec

    # -- read ---------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> list[dict]:
        return list(self._records)

    @property
    def head(self) -> str:
        return self._records[-1]["record_hash"] if self._records else EMPTY_CHAIN

    def offset(self) -> dict:
        return {"ledger": self.name, "count": len(self._records), "head": self.head}

    def torn_records_dropped(self) -> int:
        return self._torn

    # -- integrity ------------------------------------------------------------ #
    def verify_chain(self) -> dict:
        prev = EMPTY_CHAIN
        for i, rec in enumerate(self._records):
            if rec.get("seq") != i:
                raise LedgerError(f"{self.name}: record {i} has seq={rec.get('seq')}")
            if rec.get("prev_hash") != prev:
                raise LedgerError(f"{self.name}: chain break at record {i}")
            body = {k: v for k, v in rec.items() if k != "record_hash"}
            expect = chain_hash(prev, body)
            if expect != rec.get("record_hash"):
                raise LedgerError(f"{self.name}: record {i} hash mismatch (tampered)")
            prev = rec["record_hash"]
        return {"ledger": self.name, "n_records": len(self._records), "head": prev,
                "verified": True}

    # -- crash recovery --------------------------------------------------------- #
    def truncate_to(self, count: int, head: str, *, orphan_dir: pathlib.Path | None = None
                    ) -> dict:
        """Roll the ledger back to a checkpointed offset.

        Records written after the checkpoint describe work whose model state did
        not survive the crash.  They are removed from the live ledger and, if
        ``orphan_dir`` is given, preserved separately as forensic evidence -- the
        run must be able to show what it discarded, not merely that it discarded.
        """
        if count > len(self._records):
            raise LedgerError(
                f"{self.name}: checkpoint expects {count} records but only "
                f"{len(self._records)} are present -- the ledger lost durable data")
        keep = self._records[:count]
        drop = self._records[count:]
        expect_head = keep[-1]["record_hash"] if keep else EMPTY_CHAIN
        if expect_head != head:
            raise LedgerError(
                f"{self.name}: checkpoint head {head[:12]} does not match ledger "
                f"head {expect_head[:12]} at offset {count}")
        if drop and orphan_dir is not None:
            orphan_dir = pathlib.Path(orphan_dir)
            orphan_dir.mkdir(parents=True, exist_ok=True)
            opath = orphan_dir / f"orphaned_{self.name}.jsonl"
            with open(opath, "a", encoding="utf-8") as fh:
                for r in drop:
                    fh.write(json.dumps(r, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        if drop:
            self._rewrite(keep)
            self._records = keep
        return {"ledger": self.name, "kept": len(keep), "dropped": len(drop),
                "dropped_steps": [r.get("step") for r in drop],
                "torn_records_dropped": self._torn}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    path = pathlib.Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def verify_chain_file(path: pathlib.Path, name: str) -> dict:
    """Chain verification for an auditor that only has the file, not the object."""
    records = read_jsonl(path)
    prev = EMPTY_CHAIN
    for i, rec in enumerate(records):
        if rec.get("seq") != i or rec.get("prev_hash") != prev:
            return {"ledger": name, "verified": False, "failed_at": i,
                    "reason": "sequence or chain break"}
        body = {k: v for k, v in rec.items() if k != "record_hash"}
        if chain_hash(prev, body) != rec.get("record_hash"):
            return {"ledger": name, "verified": False, "failed_at": i,
                    "reason": "record hash mismatch"}
        prev = rec["record_hash"]
    return {"ledger": name, "verified": True, "n_records": len(records), "head": prev}
