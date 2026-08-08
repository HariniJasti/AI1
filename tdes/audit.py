"""The auditor: recompute every claim from the artifacts, then write the evidence.

This module is deliberately paranoid about its inputs.  It does not import any
state from the training run; it opens ``submission_artifacts/`` and ``work/``,
re-derives each property, and records both the verdict and the numbers it
derived.  If a check cannot be recomputed, it fails -- an unverifiable claim is
treated the same as a false one.

Each check returns a :class:`Check`.  ``evidence.json`` is the machine-readable
bundle; ``evidence.md`` is the table the assignment asks for.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import stat
from typing import Any, Callable

import numpy as np

from . import config as C
from .ledger import read_jsonl, verify_chain_file
from .manifest import ManifestIndex
from .mixture import MixturePlan
from .packing import materialize
from .perf import branch_performance
from .sampler import Sampler
from .shards import ShardStore
from .tokenizer import PAD_ID, Tokenizer
from .util.eventlog import read_events
from .util.hashing import sha256_bytes, sha256_file

AUDIT_SAMPLE_STEPS = 16          # batches re-materialised and re-checked in full


@dataclasses.dataclass
class Check:
    id: str
    requirement: str
    result: str                  # PASS | FAIL
    detail: str
    evidence: list[str]
    values: dict

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _ok(cond: bool) -> str:
    return "PASS" if cond else "FAIL"


class Auditor:
    def __init__(self, log=None):
        self.log = log
        self.art = C.ARTIFACTS
        self.checks: list[Check] = []
        self._load()

    # -- inputs ------------------------------------------------------------- #
    def _json(self, rel: str) -> Any:
        return json.loads((self.art / rel).read_text(encoding="utf-8"))

    def _load(self) -> None:
        self.index = ManifestIndex.load(C.MANIFEST_DIR)
        self.plan = MixturePlan.read(C.MANIFEST_DIR, self.index)
        self.store = ShardStore(self.index, C.SHARD_DIR, deep=False)
        self.events = read_events(self.art)
        self.prepare = self._json("prepare_summary.json")
        self.firewall_report = self._json("firewall_report.json")
        self.packing_report = self._json("packing_report.json")
        self.run_config = self._json("run_config.json")
        self.opus_decisions = read_jsonl(C.LEDGER_DIR / "opus_decisions.jsonl")
        self.opus_stages = self._json("ledgers/opus_stage_resolutions.json")
        self.consumption = read_jsonl(C.LEDGER_DIR / "consumption.jsonl")
        self.learning = read_jsonl(C.LEDGER_DIR / "learning.jsonl")
        self.branches = sorted({p.stem.replace("consumption_", "")
                                for p in C.LEDGER_DIR.glob("consumption_*.jsonl")
                                if not p.stem.startswith("orphaned")})

    def add(self, chk: Check) -> Check:
        self.checks.append(chk)
        if self.log:
            (self.log.pas if chk.result == "PASS" else self.log.fail)(
                f"audit_{chk.id}", detail=chk.detail[:160])
        return chk

    # ------------------------------------------------------------------ #
    # 1. tokenizer integrity
    # ------------------------------------------------------------------ #
    def check_tokenizer(self) -> Check:
        tok = Tokenizer.load(C.TOKENIZER_PATH)
        recomputed = tok.content_hash
        declared = self.index.tokenizer_hash
        mismatched = [s.shard_id for s in self.index.shards
                      if s.tokenizer_hash != recomputed]
        stale = [s for s in mismatched]
        holdout_excluded = tok.train_manifest.get("holdout_excluded") is True
        splits_used = tok.train_manifest.get("splits_used")

        # the stale-tokenizer candidate must exist and must have been refused
        stale_decisions = [d for d in self.opus_decisions
                           if d["rule"] == "tokenizer_hash_mismatch"]
        stale_refused = all(d["decision"] == "reject" for d in stale_decisions)

        admitted = set(self.prepare["admitted_shards"])
        admitted_mismatched = sorted(set(mismatched) & admitted)

        ok = (recomputed == declared and holdout_excluded and splits_used == ["train"]
              and not admitted_mismatched and stale_decisions and stale_refused)
        return self.add(Check(
            "tokenizer_integrity", "Tokenizer integrity", _ok(ok),
            (f"tokenizer.json re-hashes to {recomputed[:16]}, matching the manifest index; "
             f"trained on the train split only; {len(stale)} shard(s) carry a different "
             f"tokenizer hash and every one was rejected by OPUS and kept out of the "
             f"admitted set"),
            ["work/tokenizer.json", "manifests/manifest_index.json",
             "ledgers/opus_decisions.jsonl"],
            {"recomputed_hash": recomputed, "declared_hash": declared,
             "shards_with_other_tokenizer": stale,
             "admitted_with_other_tokenizer": admitted_mismatched,
             "tokenizer_train_manifest": tok.train_manifest,
             "stale_tokenizer_decisions": [
                 {"candidate": d["candidate_id"], "decision": d["decision"]}
                 for d in stale_decisions]}))

    # ------------------------------------------------------------------ #
    # 2. shards and manifests
    # ------------------------------------------------------------------ #
    def check_shards(self) -> Check:
        failures: list[str] = []
        rehashed = 0
        for m in self.index.shards:
            path = C.SHARD_DIR / m.shard_file
            try:
                m.validate(C.SHARD_DIR, deep=True,
                           expect_tokenizer_hash=None)
            except Exception as exc:                     # noqa: BLE001
                failures.append(f"{m.shard_id}: {exc}")
                continue
            rehashed += 1
            if stat.S_IMODE(path.stat().st_mode) & 0o222:
                failures.append(f"{m.shard_id}: shard file is writable (not sealed)")

        idx_recomputed = self.index.compute_hash()
        idx_ok = idx_recomputed == self.index.index_hash
        ok = not failures and idx_ok
        return self.add(Check(
            "shard_manifest_integrity", "Shards, manifests and sealing", _ok(ok),
            (f"{rehashed}/{len(self.index.shards)} shards re-hashed byte for byte against "
             f"their manifests; document spans tile every shard exactly; all files sealed "
             f"0444; manifest index hash recomputes to {idx_recomputed[:16]}"),
            ["manifests/", "work/shards/"],
            {"n_shards": len(self.index.shards), "deep_rehashed": rehashed,
             "n_tokens": sum(s.n_tokens for s in self.index.shards),
             "index_hash_recomputed": idx_recomputed,
             "index_hash_declared": self.index.index_hash,
             "failures": failures}))

    # ------------------------------------------------------------------ #
    # 3. evaluation firewall
    # ------------------------------------------------------------------ #
    def check_firewall(self) -> Check:
        holdout_ids = self.index.holdout_shard_ids()
        holdout_hashes = self.index.content_hashes(("val", "eval"))
        doc_index = self.index.doc_index()

        offending_records = []
        offending_docs = []
        for rec in self._all_consumption():
            for sid in rec["shard_ids"]:
                if sid in holdout_ids:
                    offending_records.append({"step": rec["step"], "shard_id": sid})
            for seq in rec["sequences"]:
                for span in seq["spans"]:
                    ent = doc_index.get(span["doc_id"])
                    if ent and ent[1].content_sha256 in holdout_hashes:
                        offending_docs.append({"step": rec["step"],
                                               "doc_id": span["doc_id"]})

        structural = self.firewall_report["structural_probe"]
        runtime = self.firewall_report["runtime_probe"]
        planted = self.firewall_report["planted_contaminants"]
        detected = {d["doc_id"] for d in self.firewall_report["contaminated_docs"]}
        contaminated_shards = {d["shard_id"] for d in self.firewall_report["contaminated_docs"]}
        admitted = set(self.prepare["admitted_shards"])

        ok = (not offending_records and not offending_docs
              and structural["blocked"] == structural["attempted"]
              and not structural["survivors"]
              and runtime.get("raised") is True
              and len(detected) >= len(planted)
              and not (contaminated_shards & admitted))
        return self.add(Check(
            "evaluation_firewall", "Evaluation firewall", _ok(ok),
            (f"{structural['blocked']}/{structural['attempted']} held-out shards refused "
             f"structurally; the runtime assertion raised on a deliberate probe; "
             f"{len(detected)} planted contaminant document(s) detected by content hash and "
             f"0 admitted; {len(self._all_consumption())} consumption records contain 0 "
             f"held-out shards and 0 held-out document hashes"),
            ["firewall_report.json", "ledgers/consumption*.jsonl"],
            {"holdout_shards": sorted(holdout_ids),
             "holdout_content_hashes": len(holdout_hashes),
             "structural_probe": structural, "runtime_probe": runtime,
             "planted_contaminants": planted, "detected_contaminants": sorted(detected),
             "contaminated_shards_admitted": sorted(contaminated_shards & admitted),
             "consumption_records_scanned": len(self._all_consumption()),
             "offending_records": offending_records[:20],
             "offending_documents": offending_docs[:20]}))

    # ------------------------------------------------------------------ #
    # 4. packing, masks and batch correctness
    # ------------------------------------------------------------------ #
    def check_packing(self) -> Check:
        sampler = Sampler(self.plan, branch="main")
        steps = self._sample_steps(AUDIT_SAMPLE_STEPS)
        by_step = {r["step"]: r for r in self.consumption}

        problems: list[str] = []
        checked = {"batches": 0, "sequences": 0, "tokens": 0, "segments": 0}

        for step in steps:
            bp = sampler.plan_batch(step)
            mb = materialize(bp.specs, self.store, seq_len=self.plan.seq_len)
            rec = by_step.get(step)
            problems += self._mask_invariants(step, mb)
            checked["batches"] += 1
            checked["sequences"] += mb.input_ids.shape[0]
            checked["tokens"] += int((mb.segment_ids >= 0).sum())
            checked["segments"] += sum(len(s.segments) for s in bp.specs)

            if rec is None:
                problems.append(f"step {step}: no consumption record")
                continue
            st = mb.stats()
            if mb.content_hash() != rec["batch_hash"]:
                problems.append(f"step {step}: batch hash differs from the ledger")
            if st["real_tokens"] != rec["real_tokens"]:
                problems.append(f"step {step}: real token count differs from the ledger")
            if st["loss_bearing_tokens"] != rec["loss_bearing_tokens"]:
                problems.append(f"step {step}: loss-bearing token count differs")
            if abs(st["packing_utilization"] - rec["packing_utilization"]) > 1e-9:
                problems.append(f"step {step}: recorded utilisation is not reproducible")

        # plan hashes must recompute
        plan_hash_problems = []
        for lane, p in self.plan.lane_plans.items():
            declared = self.packing_report["lanes"][lane]["plan_hash"]
            if p.compute_hash() != declared:
                plan_hash_problems.append(lane)

        policies = {lane: p.policy for lane, p in self.plan.lane_plans.items()}
        ok = not problems and not plan_hash_problems and len(set(policies.values())) >= 3
        return self.add(Check(
            "packing_correctness", "Packing, masks and batch correctness", _ok(ok),
            (f"{checked['batches']} batches re-materialised from sealed shards: "
             f"{checked['sequences']} sequences, {checked['segments']} segments, "
             f"{checked['tokens']} real tokens. Attention is block-diagonal and causal, "
             f"position ids restart at every segment, loss masks exclude padding, prompt "
             f"prefixes and segment-initial tokens. Recomputed batch hashes and token "
             f"counts equal the ledger; {len(set(policies.values()))} distinct packing "
             f"policies in use"),
            ["packing_report.json", "manifests/packing_plan_*.json",
             "ledgers/consumption.jsonl"],
            {"sampled_steps": steps, "checked": checked, "policies": policies,
             "plan_hash_mismatches": plan_hash_problems,
             "problems": problems[:20]}))

    def _mask_invariants(self, step: int, mb) -> list[str]:
        bad: list[str] = []
        ids, seg, pos, lm, attn = (mb.input_ids, mb.segment_ids, mb.position_ids,
                                   mb.loss_mask, mb.attention_mask)
        b, t = ids.shape
        for r in range(b):
            s = seg[r]
            real = s >= 0
            # padding
            if not np.all(ids[r][~real] == PAD_ID):
                bad.append(f"step {step} seq {r}: non-pad token in a padding slot")
            if lm[r][~real].any():
                bad.append(f"step {step} seq {r}: loss mask set on padding")
            # position ids restart per segment and increase by one
            starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]) if t else []
            for k in starts:
                if not real[k]:
                    continue
                end = k
                while end + 1 < t and s[end + 1] == s[k]:
                    end += 1
                span = pos[r][k:end + 1]
                if span[0] != 0 or not np.array_equal(span, np.arange(len(span))):
                    bad.append(f"step {step} seq {r}: position ids do not restart at 0")
                if lm[r][k]:
                    bad.append(f"step {step} seq {r}: loss mask set on a segment's first token")
            # attention never crosses a segment or reaches padding, and is causal
            a = attn[r]
            same = s[:, None] == s[None, :]
            valid = real[:, None] & real[None, :]
            causal = np.tril(np.ones((t, t), dtype=bool))
            expect = same & valid & causal
            diag = np.arange(t)
            expect[diag, diag] = True
            if not np.array_equal(a, expect):
                bad.append(f"step {step} seq {r}: attention mask is not block-diagonal causal")
            if a[real][:, ~real].any():
                bad.append(f"step {step} seq {r}: a real token attends to padding")
        return bad

    # ------------------------------------------------------------------ #
    # 5. mixture, floors
    # ------------------------------------------------------------------ #
    def check_mixture(self) -> Check:
        problems: list[str] = []
        rows = []
        for st in self.plan.stages:
            recs = [r for r in self.consumption if st.start_step <= r["step"] < st.end_step]
            counts = {l: 0 for l in C.LANE_NAMES}
            for r in recs:
                for lane, n in r["lane_counts"].items():
                    counts[lane] += n
            total = sum(counts.values()) or 1
            actual = {k: v / total for k, v in counts.items()}
            planned = st.planned_shares
            floors = st.floors

            for lane in C.LANE_NAMES:
                if abs(actual[lane] - planned[lane]) > 1e-9:
                    problems.append(
                        f"{st.name}/{lane}: actual {actual[lane]:.6f} != planned "
                        f"{planned[lane]:.6f}")
                if actual[lane] + 1e-12 < floors[lane]:
                    problems.append(
                        f"{st.name}/{lane}: actual share {actual[lane]:.4f} is below the "
                        f"protected floor {floors[lane]}")
                if abs(planned[lane] - st.resolved[lane]) > 1.0 / st.period + 1e-9:
                    problems.append(
                        f"{st.name}/{lane}: apportioned share deviates from the resolved "
                        f"weight by more than one slot")
            # a stage that requested less than a floor must carry an override
            for lane in C.LANE_NAMES:
                req = st.requested[lane] / sum(st.requested.values())
                if req < floors[lane] - 1e-12:
                    has = any(o["lane"] == lane for o in st.overrides)
                    if not has:
                        problems.append(f"{st.name}/{lane}: floor violated with no override")
                    elif abs(st.resolved[lane] - floors[lane]) > 1e-9:
                        problems.append(f"{st.name}/{lane}: override did not resolve to the floor")
            rows.append({"stage": st.name, "steps": [st.start_step, st.end_step],
                         "requested": {k: round(v, 6) for k, v in st.requested.items()},
                         "resolved": {k: round(v, 6) for k, v in st.resolved.items()},
                         "planned": {k: round(v, 6) for k, v in planned.items()},
                         "actual": {k: round(v, 6) for k, v in actual.items()},
                         "floors": floors, "overrides": st.overrides,
                         "sequences": counts})

        n_over = sum(len(st.overrides) for st in self.plan.stages)
        ok = not problems and n_over >= 1
        return self.add(Check(
            "mixture_compliance", "Mixture schedule and protected floors", _ok(ok),
            (f"realised lane shares equal the apportioned plan exactly in all "
             f"{len(rows)} stages; every lane stayed at or above its protected floor; "
             f"{n_over} floor override(s) recorded, each resolving to the floor value"),
            ["manifests/mixture_plan.json", "ledgers/consumption.jsonl",
             "ledgers/opus_stage_resolutions.json"],
            {"stages": rows, "n_floor_overrides": n_over, "problems": problems}))

    # ------------------------------------------------------------------ #
    # 6. OPUS audit trail
    # ------------------------------------------------------------------ #
    def check_opus(self) -> Check:
        ids = [d["candidate_id"] for d in self.opus_decisions]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        counts = {k: sum(1 for d in self.opus_decisions if d["decision"] == k)
                  for k in ("accept", "reject", "defer")}
        overrides = [d for d in self.opus_decisions if d.get("override") == "protected_floor"]
        refused = {d["candidate_id"] for d in self.opus_decisions if d["decision"] != "accept"}
        accepted = {d["candidate_id"] for d in self.opus_decisions if d["decision"] == "accept"}
        admitted = set(self.prepare["admitted_shards"])

        consumed_shards: set[str] = set()
        for rec in self._all_consumption():
            consumed_shards.update(rec["shard_ids"])

        leaked = sorted(refused & consumed_shards)
        unadmitted = sorted(accepted - admitted)
        rules = sorted({d["rule"] for d in self.opus_decisions})
        no_rationale = [d["candidate_id"] for d in self.opus_decisions if not d.get("rationale")]

        ok = (not dupes and not leaked and not unadmitted and not no_rationale
              and all(counts[k] > 0 for k in counts) and len(overrides) >= 1)
        return self.add(Check(
            "opus_audit_trail", "OPUS audit trail", _ok(ok),
            (f"{len(self.opus_decisions)} candidates, each with exactly one terminal "
             f"decision ({counts['accept']} accept / {counts['reject']} reject / "
             f"{counts['defer']} defer, {len(overrides)} protected-floor override); "
             f"{len(refused)} refused candidates appear in 0 consumption records; every "
             f"accepted candidate is in the admitted set; rules fired: {', '.join(rules)}"),
            ["ledgers/opus_decisions.jsonl", "ledgers/opus_stage_resolutions.json",
             "ledgers/consumption*.jsonl"],
            {"n_candidates": len(self.opus_decisions), "counts": counts,
             "rules_fired": rules, "duplicate_decisions": dupes,
             "refused_but_consumed": leaked, "accepted_but_not_admitted": unadmitted,
             "protected_floor_overrides": [
                 {"candidate": d["candidate_id"], "lane": d["lane"],
                  "prior_decision": d.get("prior_decision"),
                  "prior_rule": d.get("prior_rule"), "rationale": d["rationale"]}
                 for d in overrides],
             "policy_version": self.opus_decisions[0]["policy_version"]
             if self.opus_decisions else None}))

    # ------------------------------------------------------------------ #
    # 7. consumption ledger
    # ------------------------------------------------------------------ #
    def check_consumption_ledger(self) -> Check:
        chain = verify_chain_file(C.LEDGER_DIR / "consumption.jsonl", "consumption")
        steps = [r["step"] for r in self.consumption]
        expected = list(range(C.TOTAL_STEPS))
        gaps = sorted(set(expected) - set(steps))
        dupes = sorted({s for s in steps if steps.count(s) > 1})
        ids = [r["batch_id"] for r in self.consumption]
        id_dupes = sorted({i for i in ids if ids.count(i) > 1})
        monotonic = steps == sorted(steps)

        branch_chains = {b: verify_chain_file(C.LEDGER_DIR / f"consumption_{b}.jsonl",
                                              f"consumption_{b}")
                         for b in self.branches}
        ok = (chain["verified"] and not gaps and not dupes and not id_dupes and monotonic
              and steps == expected and all(c["verified"] for c in branch_chains.values()))
        return self.add(Check(
            "consumption_ledger", "Consumption ledger integrity", _ok(ok),
            (f"hash chain verified over {chain.get('n_records')} records; steps "
             f"0..{C.TOTAL_STEPS - 1} each appear exactly once, in order, with no gaps and "
             f"no duplicate batch ids; branch ledgers verified: "
             f"{', '.join(self.branches) or 'none'}"),
            ["ledgers/consumption.jsonl"],
            {"chain": chain, "n_records": len(self.consumption), "gaps": gaps,
             "duplicate_steps": dupes, "duplicate_batch_ids": id_dupes,
             "monotonic": monotonic, "branch_chains": branch_chains}))

    # ------------------------------------------------------------------ #
    # 8. learning ledger linkage
    # ------------------------------------------------------------------ #
    def check_learning_ledger(self) -> Check:
        chain = verify_chain_file(C.LEDGER_DIR / "learning.jsonl", "learning")
        by_batch = {r["batch_id"]: r for r in self.consumption}
        problems: list[str] = []
        joined = 0
        lane_losses: dict[str, list[float]] = {}

        for lr in self.learning:
            cr = by_batch.get(lr["batch_id"])
            if cr is None:
                problems.append(f"step {lr['step']}: learning record has no consumption record")
                continue
            joined += 1
            if lr["consumption_record_hash"] != cr["record_hash"]:
                problems.append(
                    f"step {lr['step']}: learning record points at a different consumption "
                    f"record than the one with its batch id")
            if lr["loss_bearing_tokens"] != cr["loss_bearing_tokens"]:
                problems.append(f"step {lr['step']}: loss token count disagrees with consumption")
            lane_tokens = {k: v["tokens"] for k, v in lr["per_lane"].items()}
            if sum(lane_tokens.values()) != lr["loss_bearing_tokens"]:
                problems.append(f"step {lr['step']}: per-lane token counts do not sum")
            if set(lr["per_lane"]) != set(cr["lane_counts"]):
                problems.append(f"step {lr['step']}: per-lane loss lanes differ from the batch")
            if len(lr["per_sequence_loss"]) != cr["n_sequences"]:
                problems.append(f"step {lr['step']}: per-sequence loss length mismatch")
            for lane, d in lr["per_lane"].items():
                lane_losses.setdefault(lane, []).append(d["loss"])

        losses = [r["loss"] for r in self.learning]
        first, last = (losses[:10], losses[-10:]) if losses else ([], [])
        trend = (sum(first) / len(first) - sum(last) / len(last)) if losses else 0.0

        ok = chain["verified"] and not problems and joined == len(self.learning) and joined > 0
        return self.add(Check(
            "learning_trace", "Learning trace linked to source data", _ok(ok),
            (f"{joined} learning records, each joined to its consumption record by both "
             f"batch id and the consumption record's chain hash; per-lane loss token counts "
             f"reconcile with the batch composition; mean loss fell from "
             f"{sum(first)/max(1,len(first)):.4f} to {sum(last)/max(1,len(last)):.4f}"),
            ["ledgers/learning.jsonl", "ledgers/consumption.jsonl"],
            {"chain": chain, "n_records": len(self.learning), "joined": joined,
             "loss_first10_mean": round(sum(first) / max(1, len(first)), 6),
             "loss_last10_mean": round(sum(last) / max(1, len(last)), 6),
             "loss_improvement": round(trend, 6),
             "per_lane_mean_loss": {k: round(sum(v) / len(v), 6)
                                    for k, v in sorted(lane_losses.items())},
             "problems": problems[:20]}))

    # ------------------------------------------------------------------ #
    # 9. checkpoints bound to ledger offsets
    # ------------------------------------------------------------------ #
    def check_checkpoints(self) -> Check:
        from .checkpoint import CheckpointMeta
        problems: list[str] = []
        metas = []
        for p in sorted(C.CKPT_DIR.glob("*.json")):
            try:
                m = CheckpointMeta.read(p)
            except Exception as exc:                       # noqa: BLE001
                problems.append(f"{p.name}: {exc}")
                continue
            metas.append(m)
            digest = sha256_file(C.CKPT_DIR / m.pt_file)
            if digest != m.pt_sha256:
                problems.append(f"{m.name}: payload hash differs from the sidecar")
            if m.tokenizer_hash != self.index.tokenizer_hash:
                problems.append(f"{m.name}: tokenizer hash does not match the manifests")
            if m.mixture_plan_hash != (self.plan.plan_hash or self.plan.compute_hash()):
                problems.append(f"{m.name}: mixture plan hash does not match")

            recs = (self.consumption if m.branch == "main"
                    else read_jsonl(C.LEDGER_DIR / f"consumption_{m.branch}.jsonl"))
            off = m.ledger_offsets["consumption"]
            if off["count"] > len(recs):
                problems.append(f"{m.name}: ledger offset {off['count']} exceeds the ledger")
            elif off["count"] > 0 and recs[off["count"] - 1]["record_hash"] != off["head"]:
                problems.append(f"{m.name}: ledger head at the checkpointed offset differs")

        # the expected-next-batch pin must be reproducible from the plan alone
        sampler_cache: dict[str, Sampler] = {}
        pins = 0
        for m in metas:
            exp = m.expected_next_batch
            if exp.get("batch_id") is None:
                continue
            s = sampler_cache.setdefault(m.branch, Sampler(self.plan, branch=m.branch))
            bp = s.plan_batch(exp["step"])
            mb = materialize(bp.specs, self.store, seq_len=self.plan.seq_len)
            pins += 1
            if (bp.batch_id != exp["batch_id"] or bp.plan_hash != exp["plan_hash"]
                    or mb.content_hash() != exp["batch_hash"]):
                problems.append(f"{m.name}: expected-next-batch pin is not reproducible")

        ok = not problems and len(metas) > 0
        return self.add(Check(
            "checkpoint_binding", "Checkpoints bound to ledger offsets", _ok(ok),
            (f"{len(metas)} checkpoints: sidecar hashes valid, payload hashes match, each "
             f"pinned to a ledger offset whose chain head matches the record at that "
             f"offset; {pins} expected-next-batch pins independently recomputed from the "
             f"mixture plan and found identical"),
            ["checkpoints/"],
            {"n_checkpoints": len(metas), "pins_recomputed": pins,
             "checkpoints": [{"name": m.name, "branch": m.branch, "step": m.step,
                              "consumption_offset": m.ledger_offsets["consumption"]["count"],
                              "expects": m.expected_next_batch.get("batch_id")}
                             for m in metas],
             "problems": problems}))

    # ------------------------------------------------------------------ #
    # 10. crash recovery
    # ------------------------------------------------------------------ #
    def check_crash_recovery(self) -> Check:
        marker_path = self.art / "crash_marker.json"
        marker = json.loads(marker_path.read_text()) if marker_path.exists() else None
        orphan_c = read_jsonl(C.LEDGER_DIR / "orphaned_consumption_main.jsonl")
        orphan_l = read_jsonl(C.LEDGER_DIR / "orphaned_learning_main.jsonl")

        ev = {e["event"]: e for e in self.events}
        matched = [e for e in self.events if e["event"] == "resume_next_batch_matched"]
        matched_pass = [e for e in matched if e["level"] == "PASS"]

        steps = [r["step"] for r in self.consumption]
        orphan_steps = sorted({r["step"] for r in orphan_c})
        # every orphaned step must appear exactly once in the live ledger
        re_executed = {s: steps.count(s) for s in orphan_steps}
        bad_reexec = {s: n for s, n in re_executed.items() if n != 1}

        crash_step = marker["step"] if marker else None
        resume_from = None
        for e in self.events:
            if e["event"] == "run_resumed":
                resume_from = e["fields"].get("from_step")

        ok = (marker is not None and bool(matched_pass) and not bad_reexec
              and len(orphan_c) > 0 and sorted(set(steps)) == list(range(C.TOTAL_STEPS))
              and len(steps) == C.TOTAL_STEPS)
        detail = (
            f"the run was killed with SIGKILL inside step {crash_step} after "
            f"{marker['consumption_records_at_crash'] if marker else '?'} consumption and "
            f"{marker['learning_records_at_crash'] if marker else '?'} learning records had "
            f"been fsynced. On resume the ledgers were rolled back to the checkpointed "
            f"offset, orphaning steps {orphan_steps[:3]}..{orphan_steps[-1:] } "
            f"({len(orphan_c)} consumption, {len(orphan_l)} learning records preserved "
            f"separately), the run restarted at step {resume_from}, and the first batch "
            f"produced matched the checkpoint's expected batch id, plan hash and content "
            f"hash. Every orphaned step was re-executed exactly once and the live ledger "
            f"holds steps 0..{C.TOTAL_STEPS - 1} with no gap and no duplicate.")
        return self.add(Check(
            "crash_recovery", "Crash recovery", _ok(ok), detail,
            ["crash_marker.json", "ledgers/orphaned_consumption_main.jsonl",
             "run.log:resume_next_batch_matched", "ledgers/consumption.jsonl"],
            {"crash_marker": marker, "resume_from_step": resume_from,
             "orphaned_consumption_records": len(orphan_c),
             "orphaned_learning_records": len(orphan_l),
             "orphaned_steps": orphan_steps,
             "orphaned_steps_reexecution_counts": re_executed,
             "next_batch_match_events": [e["fields"] for e in matched],
             "live_steps": len(steps), "distinct_steps": len(set(steps))}))

    # ------------------------------------------------------------------ #
    # 11. replay
    # ------------------------------------------------------------------ #
    def check_replay(self) -> Check:
        path = self.art / "replay_report_main.json"
        rep = json.loads(path.read_text()) if path.exists() else None
        if rep is None:
            return self.add(Check("replay", "Replay", "FAIL",
                                  "no replay report was produced", [], {}))

        # independent re-verification of a few steps, not trusting the report
        sampler = Sampler(self.plan, branch="main")
        by_step = {r["step"]: r for r in self.consumption}
        spot = rep["comparisons"][::max(1, len(rep["comparisons"]) // 4)][:4]
        independent = []
        for c in spot:
            step = c["step"]
            bp = sampler.plan_batch(step)
            mb = materialize(bp.specs, self.store, seq_len=self.plan.seq_len)
            rec = by_step[step]
            independent.append({"step": step,
                                "batch_hash_matches": mb.content_hash() == rec["batch_hash"],
                                "plan_hash_matches": bp.plan_hash == rec["plan_hash"]})

        ok = (rep["all_matched"] and rep["n_compared"] == rep["n_steps"]
              and all(i["batch_hash_matches"] and i["plan_hash_matches"]
                      for i in independent))
        return self.add(Check(
            "replay", "Replay of a historical interval", _ok(ok),
            (f"steps {rep['interval'][0]}..{rep['interval'][1] - 1} were reconstructed in a "
             f"separate process from the mixture plan and sealed shards alone: "
             f"{rep['n_compared']} batch ids, plan hashes, content hashes and "
             f"{rep['total_spans_checked']} token spans all identical to the original run; "
             f"the auditor independently re-verified {len(independent)} of them"),
            ["replay_report_main.json", "ledgers/consumption.jsonl"],
            {"interval": rep["interval"], "n_compared": rep["n_compared"],
             "all_matched": rep["all_matched"], "n_mismatches": rep["n_mismatches"],
             "spans_checked": rep["total_spans_checked"],
             "independent_spot_checks": independent,
             "sample": rep["comparisons"][:2]}))

    # ------------------------------------------------------------------ #
    # 12. fork lineage
    # ------------------------------------------------------------------ #
    def check_fork(self) -> Check:
        path = self.art / "fork_report.json"
        rep = json.loads(path.read_text()) if path.exists() else None
        from .checkpoint import CheckpointMeta
        branch_metas = [CheckpointMeta.read(p) for p in sorted(C.CKPT_DIR.glob("*.json"))]
        forked = [m for m in branch_metas if m.parent_run_id]

        problems = []
        if rep is None:
            problems.append("no fork report")
        if not forked:
            problems.append("no checkpoint records a parent run")
        for b in self.branches:
            chain = verify_chain_file(C.LEDGER_DIR / f"consumption_{b}.jsonl",
                                      f"consumption_{b}")
            if not chain["verified"]:
                problems.append(f"branch {b}: ledger chain broken")
        if rep and not rep.get("diverges_after_fork"):
            problems.append("the branch did not diverge from its parent after the fork point")

        ok = not problems
        return self.add(Check(
            "fork_lineage", "Fork from an earlier checkpoint", _ok(ok),
            (f"branch {rep['branch'] if rep else '?'} was started from checkpoint step "
             f"{rep['fork_from_step'] if rep else '?'} of {rep['parent'] if rep else '?'}; "
             f"its checkpoints record the parent run id and fork step, its ledger chain "
             f"verifies independently, and its batches diverge from the parent's after the "
             f"fork point ({len(rep['divergent_batches']) if rep else 0} divergent steps)"),
            ["fork_report.json", "checkpoints/", "ledgers/consumption_*.jsonl"],
            {"report": rep, "branches": self.branches,
             "forked_checkpoints": [{"name": m.name, "branch": m.branch,
                                     "parent_run_id": m.parent_run_id,
                                     "fork_from_step": m.fork_from_step} for m in forked],
             "problems": problems}))

    # ------------------------------------------------------------------ #
    # 13. throughput
    # ------------------------------------------------------------------ #
    def check_throughput(self) -> Check:
        declared = json.loads((self.art / "performance.json").read_text())
        problems = []
        recomputed = {}
        for branch in ["main"] + self.branches:
            got = branch_performance(branch)
            want = declared["branches"].get(branch)
            recomputed[branch] = {
                "tokens_per_second": got["tokens_per_second"],
                "loss_bearing_tokens_per_second": got["loss_bearing_tokens_per_second"],
                "packing_utilization": got["packing_utilization"],
                "real_tokens": got["real_tokens"],
                "loss_bearing_tokens": got["loss_bearing_tokens"],
            }
            if want is None:
                problems.append(f"{branch}: missing from performance.json")
                continue
            for key in ("real_tokens", "loss_bearing_tokens", "total_slots"):
                if got[key] != want[key]:
                    problems.append(f"{branch}.{key}: {got[key]} != {want[key]}")
            for key in ("packing_utilization", "tokens_per_second",
                        "loss_bearing_tokens_per_second"):
                a, b = got[key], want[key]
                if a is None or b is None or abs(a - b) > max(1e-6, abs(b) * 1e-6):
                    problems.append(f"{branch}.{key}: {a} != {b}")

        main = declared["branches"]["main"]
        ok = not problems
        return self.add(Check(
            "throughput", "Throughput and packing efficiency", _ok(ok),
            (f"main run: {main['n_steps']} steps in {main['wall_time_s']}s -> "
             f"{main['tokens_per_second']} tokens/s, "
             f"{main['loss_bearing_tokens_per_second']} loss-bearing tokens/s, packing "
             f"utilisation {main['packing_utilization']:.4f}. Every figure was recomputed "
             f"from the ledgers by the auditor and matched performance.json"),
            ["performance.json", "ledgers/"],
            {"declared_headline": declared["headline"], "recomputed": recomputed,
             "per_policy": main["per_policy"], "per_lane": main["per_lane"],
             "problems": problems}))

    # ------------------------------------------------------------------ #
    # 14. end-to-end execution
    # ------------------------------------------------------------------ #
    REQUIRED_EVENTS = [
        "shard_created", "manifests_validated", "eval_shard_blocked", "mixture_compiled",
        "packing_plan_built", "opus_decisions_recorded", "checkpoint_saved",
        "batches_packed", "crash_simulated", "run_resumed",
        "historical_stream_replayed", "branch_forked", "performance_measured",
        "protected_floor_enforced", "opus_protected_floor_override",
        "resume_next_batch_matched", "replay_hash_matched", "tokenizer_hash_verified",
    ]
    REQUIRED_FILES = [
        "run.log", "events.jsonl", "performance.json", "crash_marker.json",
        "firewall_report.json", "packing_report.json", "replay_report_main.json",
        "fork_report.json", "prepare_summary.json",
        "manifests/manifest_index.json", "manifests/mixture_plan.json",
        "ledgers/consumption.jsonl", "ledgers/learning.jsonl",
        "ledgers/opus_decisions.jsonl",
    ]

    def check_end_to_end(self, *, expect_files: bool = True) -> Check:
        seen = {e["event"] for e in self.events}
        missing_events = [e for e in self.REQUIRED_EVENTS if e not in seen]
        missing_files = []
        if expect_files:
            for rel in self.REQUIRED_FILES:
                if not (self.art / rel).exists():
                    missing_files.append(rel)
        ckpts = list(C.CKPT_DIR.glob("*.pt"))
        fails = [e for e in self.events if e["level"] == "FAIL"]
        ok = not missing_events and not missing_files and not fails and len(ckpts) > 0
        return self.add(Check(
            "end_to_end", "End-to-end execution", _ok(ok),
            (f"a single command produced the whole pipeline: {len(self.index.shards)} shards, "
             f"{len(self.consumption)} consumed batches over {len(self.plan.stages)} stages, "
             f"{len(ckpts)} checkpoints, one crash, one resume, one replay, one fork and this "
             f"audit; {len(self.events)} structured events logged, 0 FAIL events"),
            ["run.log", "events.jsonl", "submission_artifacts/"],
            {"missing_events": missing_events, "missing_files": missing_files,
             "n_events": len(self.events), "n_fail_events": len(fails),
             "n_checkpoints": len(ckpts)}))

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _all_consumption(self) -> list[dict]:
        out = list(self.consumption)
        for b in self.branches:
            out += read_jsonl(C.LEDGER_DIR / f"consumption_{b}.jsonl")
        return out

    def stream_fingerprint(self) -> str:
        """A single hash over every batch this run consumed, on every branch."""
        parts = []
        for rec in sorted(self._all_consumption(), key=lambda r: (r["branch"], r["step"])):
            parts.append(f'{rec["branch"]}:{rec["step"]}:{rec["plan_hash"]}:{rec["batch_hash"]}')
        return sha256_bytes("|".join(parts).encode())

    def _sample_steps(self, n: int) -> list[int]:
        total = C.TOTAL_STEPS
        if total <= n:
            return list(range(total))
        stride = total // n
        steps = sorted({min(total - 1, i * stride) for i in range(n)}
                       | {0, total - 1, C.CRASH_AT_STEP, C.REPLAY_FROM,
                          C.FORK_FROM_STEP + 1})
        return [s for s in steps if 0 <= s < total]


# --------------------------------------------------------------------------- #
# evidence rendering
# --------------------------------------------------------------------------- #

TABLE_ORDER = [
    ("tokenizer_integrity", "Manifest record"),
    ("shard_manifest_integrity", "Shard manifests + re-hash"),
    ("evaluation_firewall", "Blocked-shard event"),
    ("packing_correctness", "Packed-batch report"),
    ("mixture_compliance", "Planned versus actual shares"),
    ("opus_audit_trail", "Candidate decision records"),
    ("consumption_ledger", "Consumption ledger chain"),
    ("learning_trace", "Loss linked to source data"),
    ("checkpoint_binding", "Checkpoint sidecars"),
    ("crash_recovery", "Expected and resumed batch ids"),
    ("replay", "Original and replay hashes"),
    ("fork_lineage", "Branch lineage records"),
    ("throughput", "Performance report"),
    ("end_to_end", "Execution log"),
]


def run_audit(log, *, expect_files: bool = True) -> dict:
    log.banner("AUDIT  recompute every claim from the artifacts")
    a = Auditor(log=log)
    order: list[Callable[[], Check]] = [
        a.check_tokenizer, a.check_shards, a.check_firewall, a.check_packing,
        a.check_mixture, a.check_opus, a.check_consumption_ledger,
        a.check_learning_ledger, a.check_checkpoints, a.check_crash_recovery,
        a.check_replay, a.check_fork, a.check_throughput,
    ]
    for fn in order:
        try:
            fn()
        except Exception as exc:                            # noqa: BLE001
            a.add(Check(fn.__name__.replace("check_", ""), fn.__name__, "FAIL",
                        f"the check raised: {type(exc).__name__}: {exc}", [], {}))
    a.check_end_to_end(expect_files=True)

    by_id = {c.id: c for c in a.checks}
    n_pass = sum(1 for c in a.checks if c.result == "PASS")
    overall = "PASS" if n_pass == len(a.checks) else "FAIL"

    bundle = {
        "schema": C.SCHEMA_VERSION,
        "overall": overall,
        "summary": {"checks": len(a.checks), "passed": n_pass,
                    "failed": len(a.checks) - n_pass},
        "identity": {
            "config_hash": a.run_config["config_hash"],
            "tokenizer_hash": a.index.tokenizer_hash,
            "manifest_index_hash": a.index.index_hash,
            "mixture_plan_hash": a.plan.plan_hash,
            "policy_version": C.POLICY_VERSION,
            # One number that summarises the entire consumed data stream. Two
            # independent clean runs must produce the same value; `python
            # scripts/verify_reproducibility.py` checks exactly that.
            "stream_fingerprint": a.stream_fingerprint(),
        },
        "artifacts": _artifact_inventory(),
        "checks": [c.to_dict() for c in a.checks],
        "table": [{"requirement": by_id[cid].requirement if cid in by_id else cid,
                   "result": by_id[cid].result if cid in by_id else "FAIL",
                   "evidence": ev,
                   "check_id": cid}
                  for cid, ev in TABLE_ORDER],
    }
    (C.ARTIFACTS / "evidence.json").write_text(
        json.dumps(bundle, indent=1, sort_keys=True), encoding="utf-8")
    (C.ARTIFACTS / "evidence.md").write_text(render_markdown(bundle), encoding="utf-8")

    log.info("audit_completed", checks=len(a.checks), passed=n_pass,
             failed=len(a.checks) - n_pass, overall=overall)
    if overall == "PASS":
        log.pas("audit_completed", checks=len(a.checks), overall=overall)
    else:
        log.fail("audit_completed", failed=[c.id for c in a.checks if c.result == "FAIL"])
    return bundle


def _artifact_inventory() -> list[dict]:
    out = []
    for p in sorted(C.ARTIFACTS.rglob("*")):
        if p.is_file() and p.name not in ("evidence.json", "evidence.md"):
            out.append({"path": str(p.relative_to(C.ARTIFACTS)),
                        "bytes": p.stat().st_size,
                        "sha256": sha256_file(p)})
    return out


def render_markdown(bundle: dict) -> str:
    by_id = {c["id"]: c for c in bundle["checks"]}
    lines = [
        "# TDES-V5 Evidence Bundle",
        "",
        f"**Overall: {bundle['overall']}** "
        f"({bundle['summary']['passed']}/{bundle['summary']['checks']} checks passed)",
        "",
        "Every row below was produced by `tdes/audit.py`, which reads only the generated",
        "artifacts and recomputes the property from scratch. No verdict in this file is",
        "written by the training run itself.",
        "",
        "## Identity",
        "",
        "| Item | Hash |",
        "| --- | --- |",
    ]
    for k, v in bundle["identity"].items():
        lines.append(f"| {k} | `{v}` |")

    lines += ["", "## Requirements", "",
              "| Requirement | Result | Evidence |", "| --- | --- | --- |"]
    for row in bundle["table"]:
        chk = by_id.get(row["check_id"], {})
        lines.append(f"| {row['requirement']} | **{row['result']}** | "
                     f"{row['evidence']} — `{', '.join(chk.get('evidence', [])) or 'n/a'}` |")

    lines += ["", "## What each check verified", ""]
    for c in bundle["checks"]:
        lines += [f"### {c['requirement']} — **{c['result']}**", "", c["detail"], ""]
        ev = ", ".join(f"`{e}`" for e in c["evidence"])
        if ev:
            lines += [f"Evidence: {ev}", ""]

    lines += ["## Artifact inventory", "",
              "| File | Bytes | SHA-256 |", "| --- | ---: | --- |"]
    for a in bundle["artifacts"]:
        lines.append(f"| `{a['path']}` | {a['bytes']} | `{a['sha256'][:32]}…` |")
    lines.append("")
    return "\n".join(lines)
