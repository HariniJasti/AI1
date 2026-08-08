"""Replay: reconstruct a historical interval of the data stream and prove it matches.

Replay rebuilds the sampler from artifacts and asks for the batches at steps
``[start, end)``.  It never reads the ledger to *construct* anything -- the
ledger is only the thing being checked against.  For each step it compares:

* ``batch_id``    -- identity
* ``plan_hash``   -- the token spans (which shard, which document, which range)
* ``batch_hash``  -- the materialised tensors (ids, segments, positions, masks)
* span-by-span equality, so a mismatch says *where* it happened

Matching ``batch_hash`` is the strong claim: the same bytes came out of the same
sealed shards through the same packer, in a different process, after a crash.
"""

from __future__ import annotations

import json
import pathlib

from . import config as C
from .ledger import read_jsonl
from .system import load_system
from .trainer import ledger_paths


def replay_interval(branch: str, start: int, end: int, log) -> dict:
    log.banner(f"REPLAY  branch={branch} steps [{start}, {end})")
    sys = load_system(log)
    sampler = sys.sampler(branch)

    cpath, _ = ledger_paths(branch)
    original = {r["step"]: r for r in read_jsonl(cpath) if r.get("kind") == "consumption"}

    comparisons: list[dict] = []
    mismatches: list[dict] = []

    for step in range(start, end):
        rec = original.get(step)
        if rec is None:
            mismatches.append({"step": step, "reason": "no consumption record"})
            continue
        bp = sampler.plan_batch(step)
        mb = sampler.materialize(bp, sys.store)
        got = {"batch_id": bp.batch_id, "plan_hash": bp.plan_hash,
               "batch_hash": mb.content_hash(),
               "spans": [s.spans() for s in bp.specs]}
        want = {"batch_id": rec["batch_id"], "plan_hash": rec["plan_hash"],
                "batch_hash": rec["batch_hash"],
                "spans": [s["spans"] for s in rec["sequences"]]}

        diffs = [k for k in ("batch_id", "plan_hash", "batch_hash", "spans")
                 if got[k] != want[k]]
        comparisons.append({
            "step": step,
            "batch_id": {"original": want["batch_id"], "replay": got["batch_id"]},
            "plan_hash": {"original": want["plan_hash"], "replay": got["plan_hash"]},
            "batch_hash": {"original": want["batch_hash"], "replay": got["batch_hash"]},
            "n_spans": sum(len(s) for s in got["spans"]),
            "spans_identical": got["spans"] == want["spans"],
            "matched": not diffs,
        })
        if diffs:
            mismatches.append({"step": step, "fields": diffs,
                               "original": {k: want[k] for k in diffs if k != "spans"},
                               "replay": {k: got[k] for k in diffs if k != "spans"}})

    all_matched = not mismatches and len(comparisons) == (end - start)
    report = {
        "branch": branch,
        "interval": [start, end],
        "n_steps": end - start,
        "n_compared": len(comparisons),
        "all_matched": all_matched,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "comparisons": comparisons,
        "total_spans_checked": sum(c["n_spans"] for c in comparisons),
    }
    path = pathlib.Path(C.ARTIFACTS) / f"replay_report_{branch}.json"
    path.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")

    if all_matched:
        log.pas("replay_hash_matched", branch=branch, interval=f"[{start},{end})",
                steps=len(comparisons), spans=report["total_spans_checked"],
                report=path.name)
        log.info("historical_stream_replayed", branch=branch, steps=len(comparisons))
    else:
        log.fail("replay_hash_matched", branch=branch, mismatches=len(mismatches))
    return report


def compare_branches(branch_a: str, branch_b: str, fork_step: int, log) -> dict:
    """Show that a fork shares its parent's history and then diverges."""
    ca, _ = ledger_paths(branch_a)
    cb, _ = ledger_paths(branch_b)
    a = {r["step"]: r for r in read_jsonl(ca) if r.get("kind") == "consumption"}
    b = {r["step"]: r for r in read_jsonl(cb) if r.get("kind") == "consumption"}

    shared = sorted(set(a) & set(b))
    divergent = [s for s in shared if a[s]["batch_hash"] != b[s]["batch_hash"]]
    identical = [s for s in shared if a[s]["batch_hash"] == b[s]["batch_hash"]]
    report = {
        "parent": branch_a, "branch": branch_b, "fork_from_step": fork_step,
        "branch_steps": sorted(b),
        "overlapping_steps": shared,
        "identical_batches": identical,
        "divergent_batches": divergent,
        "diverges_after_fork": bool(divergent) and min(divergent) > fork_step,
        "example": ({"step": divergent[0],
                     "parent_batch_hash": a[divergent[0]]["batch_hash"][:16],
                     "branch_batch_hash": b[divergent[0]]["batch_hash"][:16]}
                    if divergent else None),
    }
    log.info("branch_compared", parent=branch_a, branch=branch_b,
             overlapping=len(shared), divergent=len(divergent))
    return report
