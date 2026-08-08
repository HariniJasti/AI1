"""The training engine: consume, learn, record, checkpoint, survive.

One loop, four modes, all driven by the same code path:

``fresh``   start at step 0
``resume``  reload the newest checkpoint for the branch, roll the ledgers back
            to its offsets, and prove the next batch is the expected one
``fork``    start a new branch from a *historical* checkpoint of another branch
``crash``   die by ``SIGKILL`` mid-step, with records already on disk

Per step the engine:

1. plans the batch (pure function of the step);
2. runs the firewall assertion over its spans;
3. materialises tensors and hashes them;
4. appends a consumption record (data in);
5. runs forward/backward/step;
6. appends a learning record that names the consumption record it came from.

The consumption record is written **before** the optimiser step, so a crash can
leave consumption ahead of learning -- which is exactly the inconsistency that
recovery has to resolve, rather than one the demo avoids.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import signal
import time

import numpy as np
import torch

from . import config as C
from .checkpoint import (CheckpointMeta, checkpoint_name, latest_checkpoint,
                         load_checkpoint, save_checkpoint)
from .ledger import Ledger
from .model import TinyGPT, lr_at, masked_loss
from .sampler import BatchPlan
from .system import System, load_system
from .util.hashing import sha256_obj

CRASH_EXIT_MARKER = "crash_marker.json"


@dataclasses.dataclass
class TrainArgs:
    run_id: str
    branch: str = "main"
    end_step: int = C.TOTAL_STEPS
    resume: bool = False
    fork_from_branch: str | None = None
    fork_from_step: int | None = None
    crash_at: int | None = None
    checkpoint_every: int = C.CHECKPOINT_EVERY
    seed: int = C.MASTER_SEED


def ledger_paths(branch: str) -> tuple[pathlib.Path, pathlib.Path]:
    if branch == "main":
        return C.LEDGER_DIR / "consumption.jsonl", C.LEDGER_DIR / "learning.jsonl"
    return (C.LEDGER_DIR / f"consumption_{branch}.jsonl",
            C.LEDGER_DIR / f"learning_{branch}.jsonl")


def build_model(seed: int) -> tuple[TinyGPT, torch.optim.Optimizer]:
    torch.manual_seed(seed)
    model = TinyGPT()
    opt = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE, betas=(0.9, 0.95),
                            weight_decay=0.01)
    return model, opt


def _tensors(mb) -> dict:
    return {
        "input_ids": torch.from_numpy(mb.input_ids),
        "position_ids": torch.from_numpy(mb.position_ids),
        "attention_mask": torch.from_numpy(mb.attention_mask),
        "loss_mask": torch.from_numpy(mb.loss_mask.astype(np.int64)),
    }


def expected_batch_record(sampler, store, step: int) -> dict:
    """Everything needed to prove that a future batch is the right one."""
    if step >= C.TOTAL_STEPS:
        return {"step": step, "batch_id": None, "plan_hash": None, "batch_hash": None,
                "note": "curriculum exhausted"}
    bp = sampler.plan_batch(step)
    mb = sampler.materialize(bp, store)
    return {"step": step, "batch_id": bp.batch_id, "plan_hash": bp.plan_hash,
            "batch_hash": mb.content_hash(),
            "lane_counts": bp.lane_counts,
            "first_span": bp.specs[0].spans()[0]}


def consumption_payload(sys: System, bp: BatchPlan, mb, run_id: str) -> dict:
    st = mb.stats()
    return {
        "kind": "consumption",
        "run_id": run_id,
        "branch": bp.branch,
        "step": bp.step,
        "batch_id": bp.batch_id,
        "stage": bp.stage,
        "lane_counts": bp.lane_counts,
        "lane_epochs": bp.epochs,
        "sequences": [{"lane": s.lane, "policy": s.policy, "spans": s.spans()}
                      for s in bp.specs],
        "shard_ids": sorted(bp.shard_ids()),
        "n_sequences": st["n_sequences"],
        "seq_len": st["seq_len"],
        "total_slots": st["total_slots"],
        "real_tokens": st["real_tokens"],
        "pad_tokens": st["pad_tokens"],
        "loss_bearing_tokens": st["loss_bearing_tokens"],
        "packing_utilization": round(st["packing_utilization"], 10),
        "plan_hash": bp.plan_hash,
        "batch_hash": mb.content_hash(),
        "mixture_plan_hash": sys.plan.plan_hash,
        "tokenizer_hash": sys.tokenizer_hash,
    }


def learning_payload(run_id: str, bp: BatchPlan, mb, *, loss: float, per_seq: list[float],
                     grad_norm: float, lr: float, wall: float, tokens_seen: int,
                     loss_tokens_seen: int, consumption_hash: str) -> dict:
    per_lane: dict[str, dict] = {}
    lm = mb.loss_mask[:, 1:].sum(axis=1)
    for i, spec in enumerate(mb.specs):
        d = per_lane.setdefault(spec.lane, {"loss_sum": 0.0, "tokens": 0, "sequences": 0})
        d["loss_sum"] += float(per_seq[i]) * int(lm[i])
        d["tokens"] += int(lm[i])
        d["sequences"] += 1
    for d in per_lane.values():
        d["loss"] = d["loss_sum"] / d["tokens"] if d["tokens"] else 0.0
        d["loss_sum"] = round(d["loss_sum"], 8)
        d["loss"] = round(d["loss"], 8)

    return {
        "kind": "learning",
        "run_id": run_id,
        "branch": bp.branch,
        "step": bp.step,
        "batch_id": bp.batch_id,
        "stage": bp.stage,
        "loss": round(loss, 8),
        "per_sequence_loss": [round(float(x), 8) for x in per_seq],
        "per_sequence_lane": [s.lane for s in mb.specs],
        "per_lane": dict(sorted(per_lane.items())),
        "loss_bearing_tokens": int(mb.loss_mask[:, 1:].sum()),
        "grad_norm": round(grad_norm, 8),
        "lr": lr,
        "step_wall_time_s": round(wall, 8),
        "tokens_seen_cumulative": tokens_seen,
        "loss_tokens_seen_cumulative": loss_tokens_seen,
        "consumption_record_hash": consumption_hash,
    }


# --------------------------------------------------------------------------- #


def train(args: TrainArgs, log) -> dict:
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2))))
    sys = load_system(log)
    sampler = sys.sampler(args.branch)
    model, opt = build_model(args.seed)

    cpath, lpath = ledger_paths(args.branch)
    consumption = Ledger(cpath, f"consumption_{args.branch}")
    learning = Ledger(lpath, f"learning_{args.branch}")

    start_step = 0
    tokens_seen = 0
    loss_tokens_seen = 0
    parent_run_id = None
    fork_from_step = None
    expected_next: dict | None = None
    recovery: dict = {}

    # -- resume -------------------------------------------------------------- #
    if args.resume:
        meta = latest_checkpoint(C.CKPT_DIR, args.branch)
        if meta is None:
            raise RuntimeError(f"no checkpoint to resume for branch {args.branch!r}")
        _, verified = load_checkpoint(C.CKPT_DIR, meta.name, model, opt)
        log.pas("checkpoint_loaded", name=meta.name, step=meta.step,
                model_state_hash=verified["model_state_hash"][:16],
                pt_sha=verified["pt_sha256"][:12])

        off = meta.ledger_offsets
        rc = consumption.truncate_to(off["consumption"]["count"], off["consumption"]["head"],
                                     orphan_dir=C.LEDGER_DIR)
        rl = learning.truncate_to(off["learning"]["count"], off["learning"]["head"],
                                  orphan_dir=C.LEDGER_DIR)
        recovery = {"consumption": rc, "learning": rl}
        log.info("ledger_rolled_back", consumption_kept=rc["kept"],
                 consumption_dropped=rc["dropped"], learning_kept=rl["kept"],
                 learning_dropped=rl["dropped"],
                 dropped_steps=rc["dropped_steps"],
                 torn_writes_recovered=rc["torn_records_dropped"] + rl["torn_records_dropped"])

        start_step = meta.next_step
        tokens_seen = meta.tokens_seen
        loss_tokens_seen = meta.loss_tokens_seen
        expected_next = meta.expected_next_batch
        parent_run_id, fork_from_step = meta.parent_run_id, meta.fork_from_step
        log.info("run_resumed", branch=args.branch, from_step=start_step,
                 expected_batch=expected_next.get("batch_id"))

    # -- fork ------------------------------------------------------------------ #
    elif args.fork_from_branch is not None:
        name = checkpoint_name(args.fork_from_branch, args.fork_from_step)
        meta = CheckpointMeta.read(C.CKPT_DIR / f"{name}.json")
        _, verified = load_checkpoint(C.CKPT_DIR, name, model, opt)
        start_step = meta.next_step
        tokens_seen = meta.tokens_seen
        loss_tokens_seen = meta.loss_tokens_seen
        parent_run_id = meta.run_id
        fork_from_step = meta.step
        log.pas("branch_forked", branch=args.branch, parent=meta.branch,
                parent_run_id=meta.run_id, from_checkpoint=name, from_step=meta.step,
                model_state_hash=verified["model_state_hash"][:16])

    else:
        log.info("run_started", branch=args.branch, from_step=0, params=model.n_params())

    # -- the loop ---------------------------------------------------------------- #
    perf_steps: list[dict] = []
    crashed = False
    first_iteration = True

    for step in range(start_step, args.end_step):
        t0 = time.perf_counter()
        bp = sampler.plan_batch(step)
        sys.firewall.assert_batch_clean(bp.shard_ids(), sys.admitted,
                                        where=f"step {step}")
        mb = sampler.materialize(bp, sys.store)
        batch_hash = mb.content_hash()

        if first_iteration and expected_next is not None:
            ok = (bp.batch_id == expected_next["batch_id"]
                  and bp.plan_hash == expected_next["plan_hash"]
                  and batch_hash == expected_next["batch_hash"])
            fields = {
                "expected_batch_id": expected_next["batch_id"], "actual_batch_id": bp.batch_id,
                "expected_plan_hash": (expected_next["plan_hash"] or "")[:16],
                "actual_plan_hash": bp.plan_hash[:16],
                "expected_batch_hash": (expected_next["batch_hash"] or "")[:16],
                "actual_batch_hash": batch_hash[:16],
            }
            if ok:
                log.pas("resume_next_batch_matched", **fields)
            else:
                log.fail("resume_next_batch_matched", **fields)
                raise RuntimeError("resumed batch does not match the checkpointed expectation")
            recovery["next_batch_match"] = dict(fields, matched=True)
        first_iteration = False

        crec = consumption.append(consumption_payload(sys, bp, mb, args.run_id))

        if args.crash_at is not None and step == args.crash_at and not crashed:
            marker = {"run_id": args.run_id, "branch": args.branch, "step": step,
                      "batch_id": bp.batch_id,
                      "consumption_records_at_crash": len(consumption),
                      "learning_records_at_crash": len(learning),
                      "signal": "SIGKILL"}
            (C.ARTIFACTS / CRASH_EXIT_MARKER).write_text(
                json.dumps(marker, indent=1, sort_keys=True), encoding="utf-8")
            log.warn("crash_simulated", **marker)
            os.kill(os.getpid(), signal.SIGKILL)      # uncatchable: no cleanup, no flush

        tensors = _tensors(mb)
        logits = model(tensors["input_ids"], tensors["position_ids"],
                       tensors["attention_mask"])
        loss, per_seq, _ = masked_loss(logits, tensors["input_ids"], tensors["loss_mask"])
        loss_value = float(loss.detach())
        per_seq_values = [float(x) for x in per_seq.detach().tolist()]

        lr = lr_at(step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
        opt.step()

        wall = time.perf_counter() - t0
        st = mb.stats()
        tokens_seen += st["real_tokens"]
        loss_tokens_seen += st["loss_bearing_tokens"]

        learning.append(learning_payload(
            args.run_id, bp, mb, loss=loss_value,
            per_seq=per_seq_values, grad_norm=gnorm, lr=lr,
            wall=wall, tokens_seen=tokens_seen, loss_tokens_seen=loss_tokens_seen,
            consumption_hash=crec["record_hash"]))

        perf_steps.append({"step": step, "wall_s": wall, "slots": st["total_slots"],
                           "real_tokens": st["real_tokens"],
                           "loss_tokens": st["loss_bearing_tokens"],
                           "utilization": st["packing_utilization"]})

        if step % 10 == 0 or step == args.end_step - 1:
            log.step("train_step", step=step, stage=bp.stage, loss=round(loss_value, 5),
                     lr=round(lr, 7), util=round(st["packing_utilization"], 4),
                     loss_tokens=st["loss_bearing_tokens"],
                     lanes=bp.lane_counts, batch=bp.batch_id[:18],
                     batch_hash=batch_hash[:12])

        done = step + 1
        if done % args.checkpoint_every == 0 or done == args.end_step:
            meta = save_checkpoint(
                C.CKPT_DIR, name=checkpoint_name(args.branch, step), model=model,
                optimizer=opt,
                meta_fields={
                    "run_id": args.run_id, "branch": args.branch,
                    "parent_run_id": parent_run_id, "fork_from_step": fork_from_step,
                    "step": step, "next_step": step + 1, "stage": bp.stage,
                    "tokens_seen": tokens_seen, "loss_tokens_seen": loss_tokens_seen,
                    "ledger_offsets": {"consumption": consumption.offset(),
                                       "learning": learning.offset()},
                    "expected_next_batch": expected_batch_record(sampler, sys.store, step + 1),
                    **sys.identity(),
                })
            log.pas("checkpoint_saved", name=meta.name, step=step,
                    consumption_records=meta.ledger_offsets["consumption"]["count"],
                    learning_records=meta.ledger_offsets["learning"]["count"],
                    expects_next=meta.expected_next_batch["batch_id"],
                    meta_hash=meta.meta_hash[:12])

    if perf_steps:
        packed_slots = sum(p["slots"] for p in perf_steps)
        packed_real = sum(p["real_tokens"] for p in perf_steps)
        log.info("batches_packed", branch=args.branch, batches=len(perf_steps),
                 sequences=len(perf_steps) * C.BATCH_SEQS, slots=packed_slots,
                 real_tokens=packed_real, loss_tokens=sum(p["loss_tokens"] for p in perf_steps),
                 mean_utilization=round(packed_real / max(1, packed_slots), 6),
                 first_step=perf_steps[0]["step"], last_step=perf_steps[-1]["step"])

    consumption.verify_chain()
    learning.verify_chain()
    log.pas("ledger_chain_verified", branch=args.branch,
            consumption=len(consumption), learning=len(learning))

    result = {
        "run_id": args.run_id,
        "branch": args.branch,
        "start_step": start_step,
        "end_step": args.end_step,
        "steps_executed": len(perf_steps),
        "tokens_seen": tokens_seen,
        "loss_tokens_seen": loss_tokens_seen,
        "consumption_records": len(consumption),
        "learning_records": len(learning),
        "recovery": recovery,
        "perf_steps": perf_steps,
        "final_loss": (json.loads(json.dumps(learning.records[-1]["loss"]))
                       if len(learning) else None),
        "result_hash": "",
    }
    result["result_hash"] = sha256_obj({k: v for k, v in result.items()
                                        if k not in ("perf_steps", "result_hash")})
    return result
