"""Throughput and packing efficiency, derived entirely from the ledgers.

Nothing here is measured a second time.  Every number in ``performance.json`` is
recomputed from records that were written during training:

* wall time per step comes from the learning ledger;
* token, pad and loss-bearing counts come from the consumption ledger;
* per-lane and per-policy utilisation are recomputed from the recorded spans,
  not from a running total.

That is deliberate.  The audit re-derives the same numbers from the same files
and compares, so a throughput claim that cannot be reconstructed is caught
rather than believed.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
from typing import Iterable

from . import config as C
from .ledger import read_jsonl
from .trainer import ledger_paths


def _span_tokens(seq: dict) -> int:
    return sum(s["tok_end"] - s["tok_start"] for s in seq["spans"])


def branch_performance(branch: str) -> dict:
    cpath, lpath = ledger_paths(branch)
    cons = [r for r in read_jsonl(cpath) if r.get("kind") == "consumption"]
    learn = {r["step"]: r for r in read_jsonl(lpath) if r.get("kind") == "learning"}
    if not cons:
        return {"branch": branch, "n_steps": 0}

    per_lane: dict[str, dict] = {}
    per_policy: dict[str, dict] = {}
    per_stage: dict[str, dict] = {}
    total_slots = total_real = total_pad = total_loss = 0
    wall = 0.0
    step_walls: list[float] = []

    for rec in cons:
        seq_len = rec["seq_len"]
        total_slots += rec["total_slots"]
        total_real += rec["real_tokens"]
        total_pad += rec["pad_tokens"]
        total_loss += rec["loss_bearing_tokens"]

        lrec = learn.get(rec["step"])
        if lrec:
            wall += lrec["step_wall_time_s"]
            step_walls.append(lrec["step_wall_time_s"])

        st = per_stage.setdefault(rec["stage"], {"steps": 0, "slots": 0, "real": 0,
                                                 "loss": 0, "wall_s": 0.0,
                                                 "lane_sequences": {}})
        st["steps"] += 1
        st["slots"] += rec["total_slots"]
        st["real"] += rec["real_tokens"]
        st["loss"] += rec["loss_bearing_tokens"]
        if lrec:
            st["wall_s"] += lrec["step_wall_time_s"]
        for lane, n in rec["lane_counts"].items():
            st["lane_sequences"][lane] = st["lane_sequences"].get(lane, 0) + n

        loss_by_seq = None
        if lrec:
            loss_by_seq = lrec.get("per_sequence_loss")

        for i, seq in enumerate(rec["sequences"]):
            real = _span_tokens(seq)
            for bucket, key in ((per_lane, seq["lane"]), (per_policy, seq["policy"])):
                d = bucket.setdefault(key, {"sequences": 0, "real_tokens": 0,
                                            "slots": 0, "loss_sum": 0.0, "loss_seqs": 0})
                d["sequences"] += 1
                d["real_tokens"] += real
                d["slots"] += seq_len
                if loss_by_seq and i < len(loss_by_seq):
                    d["loss_sum"] += loss_by_seq[i]
                    d["loss_seqs"] += 1

    for bucket in (per_lane, per_policy):
        for d in bucket.values():
            d["packing_utilization"] = round(d["real_tokens"] / max(1, d["slots"]), 6)
            d["mean_loss"] = round(d["loss_sum"] / d["loss_seqs"], 6) if d["loss_seqs"] else None
            d.pop("loss_sum")
            d.pop("loss_seqs")

    for d in per_stage.values():
        tot = sum(d["lane_sequences"].values()) or 1
        d["lane_shares"] = {k: round(v / tot, 6) for k, v in sorted(d["lane_sequences"].items())}
        d["packing_utilization"] = round(d["real"] / max(1, d["slots"]), 6)
        d["wall_s"] = round(d["wall_s"], 4)

    return {
        "branch": branch,
        "n_steps": len(cons),
        "wall_time_s": round(wall, 4),
        "mean_step_s": round(statistics.mean(step_walls), 6) if step_walls else None,
        "median_step_s": round(statistics.median(step_walls), 6) if step_walls else None,
        "total_slots": total_slots,
        "real_tokens": total_real,
        "pad_tokens": total_pad,
        "loss_bearing_tokens": total_loss,
        "packing_utilization": round(total_real / max(1, total_slots), 6),
        "loss_token_ratio": round(total_loss / max(1, total_slots), 6),
        "tokens_per_second": round(total_real / wall, 3) if wall else None,
        "loss_bearing_tokens_per_second": round(total_loss / wall, 3) if wall else None,
        "slots_per_second": round(total_slots / wall, 3) if wall else None,
        "per_lane": dict(sorted(per_lane.items())),
        "per_policy": dict(sorted(per_policy.items())),
        "per_stage": dict(sorted(per_stage.items())),
    }


def build_performance_report(branches: Iterable[str], log=None) -> dict:
    report = {
        "schema": "tdes-performance-1",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_threads": _torch_threads(),
            "torch_version": _torch_version(),
        },
        "model": {
            "d_model": C.D_MODEL, "n_layer": C.N_LAYER, "n_head": C.N_HEAD,
            "vocab_size": C.VOCAB_SIZE, "seq_len": C.SEQ_LEN, "batch_seqs": C.BATCH_SEQS,
        },
        "branches": {b: branch_performance(b) for b in branches},
        "note": ("Every figure is recomputed from ledgers/*.jsonl; the auditor "
                 "re-derives them independently and compares."),
    }
    main = report["branches"].get("main", {})
    report["headline"] = {
        "steps": main.get("n_steps"),
        "wall_time_s": main.get("wall_time_s"),
        "tokens_per_second": main.get("tokens_per_second"),
        "loss_bearing_tokens_per_second": main.get("loss_bearing_tokens_per_second"),
        "packing_utilization": main.get("packing_utilization"),
    }
    path = C.ARTIFACTS / "performance.json"
    path.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    if log is not None:
        log.pas("performance_measured", **{k: v for k, v in report["headline"].items()
                                           if v is not None})
    return report


def _torch_threads() -> int | None:
    try:
        import torch
        return torch.get_num_threads()
    except Exception:
        return None


def _torch_version() -> str | None:
    try:
        import torch
        return torch.__version__
    except Exception:
        return None
