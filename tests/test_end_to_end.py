"""Integration tests against the artifacts a real run produced.

These deliberately re-assert the audit's conclusions from a different direction:
the auditor writes the evidence, these tests check the underlying files without
consulting it.  Run ``python run_demo.py`` first; otherwise they skip.
"""

from __future__ import annotations

import json

import pytest

from tdes import config as C
from tdes.checkpoint import CheckpointMeta
from tdes.ledger import read_jsonl, verify_chain_file
from tdes.manifest import ManifestIndex
from tdes.mixture import MixturePlan
from tdes.packing import materialize
from tdes.perf import branch_performance
from tdes.sampler import Sampler
from tdes.shards import ShardStore
from tdes.util.eventlog import read_events

from .conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def art():
    index = ManifestIndex.load(C.MANIFEST_DIR)
    plan = MixturePlan.read(C.MANIFEST_DIR, index)
    return {
        "index": index,
        "plan": plan,
        "store": ShardStore(index, C.SHARD_DIR, deep=False),
        "consumption": read_jsonl(C.LEDGER_DIR / "consumption.jsonl"),
        "learning": read_jsonl(C.LEDGER_DIR / "learning.jsonl"),
        "events": read_events(C.ARTIFACTS),
        "evidence": json.loads((C.ARTIFACTS / "evidence.json").read_text()),
    }


class TestRequiredOutputs:
    @pytest.mark.parametrize("rel", [
        "run.log", "evidence.json", "evidence.md", "performance.json",
        "manifests/manifest_index.json", "manifests/mixture_plan.json",
        "ledgers/consumption.jsonl", "ledgers/learning.jsonl",
        "ledgers/opus_decisions.jsonl", "crash_marker.json",
        "replay_report_main.json", "fork_report.json",
    ])
    def test_file_exists(self, rel):
        assert (C.ARTIFACTS / rel).exists(), f"missing required artifact {rel}"

    def test_directories_exist(self):
        for d in ("manifests", "ledgers", "checkpoints"):
            assert (C.ARTIFACTS / d).is_dir()

    @pytest.mark.parametrize("event", [
        "tokenizer_hash_verified", "eval_shard_blocked", "checkpoint_saved",
        "resume_next_batch_matched", "replay_hash_matched",
    ])
    def test_required_pass_event_present(self, art, event):
        hits = [e for e in art["events"] if e["event"] == event and e["level"] == "PASS"]
        assert hits, f"run.log has no [PASS] {event}"

    @pytest.mark.parametrize("event", [
        "shard_created", "manifests_validated", "mixture_compiled", "batches_packed",
        "opus_decisions_recorded", "crash_simulated", "run_resumed",
        "historical_stream_replayed", "branch_forked", "performance_measured",
        "audit_completed",
    ])
    def test_required_event_present(self, art, event):
        assert any(e["event"] == event for e in art["events"]), f"no {event} event"

    def test_no_failure_events(self, art):
        fails = [e for e in art["events"] if e["level"] == "FAIL"]
        assert not fails, f"run.log contains FAIL events: {[e['event'] for e in fails]}"


class TestEvidenceBundle:
    def test_overall_pass(self, art):
        assert art["evidence"]["overall"] == "PASS"

    def test_every_check_passed(self, art):
        failed = [c["id"] for c in art["evidence"]["checks"] if c["result"] != "PASS"]
        assert not failed, f"failed checks: {failed}"

    def test_table_covers_the_assignment_rows(self, art):
        reqs = {r["requirement"] for r in art["evidence"]["table"]}
        for needed in ("Tokenizer integrity", "Evaluation firewall",
                       "Packing, masks and batch correctness",
                       "Mixture schedule and protected floors", "OPUS audit trail",
                       "Crash recovery", "Replay of a historical interval",
                       "Learning trace linked to source data",
                       "Throughput and packing efficiency"):
            assert needed in reqs, f"evidence table is missing '{needed}'"

    def test_every_check_carries_evidence_and_values(self, art):
        for c in art["evidence"]["checks"]:
            assert c["detail"], f"{c['id']} has no detail"
            assert c["values"], f"{c['id']} recorded no derived values"

    def test_markdown_matches_the_json(self, art):
        md = (C.ARTIFACTS / "evidence.md").read_text()
        assert art["evidence"]["overall"] in md
        for c in art["evidence"]["checks"]:
            assert c["requirement"] in md

    def test_inventory_hashes_are_current(self, art):
        from tdes.util.hashing import sha256_file
        checked = 0
        for entry in art["evidence"]["artifacts"]:
            p = C.ARTIFACTS / entry["path"]
            if not p.exists() or p.suffix == ".pt":
                continue
            if entry["path"] in ("run.log", "events.jsonl"):
                continue                                  # still being appended to
            assert sha256_file(p) == entry["sha256"], f"{entry['path']} changed after audit"
            checked += 1
        assert checked > 5


class TestConsumptionStream:
    def test_every_step_exactly_once(self, art):
        steps = [r["step"] for r in art["consumption"]]
        assert steps == list(range(C.TOTAL_STEPS)), "gap, duplicate or reordering"

    def test_chain_verifies(self):
        assert verify_chain_file(C.LEDGER_DIR / "consumption.jsonl", "c")["verified"]
        assert verify_chain_file(C.LEDGER_DIR / "learning.jsonl", "l")["verified"]

    def test_no_holdout_shard_was_ever_consumed(self, art):
        holdout = art["index"].holdout_shard_ids()
        for r in art["consumption"]:
            assert not (set(r["shard_ids"]) & holdout), f"step {r['step']} touched holdout"

    def test_only_admitted_shards_were_consumed(self, art):
        admitted = {s for ids in art["plan"].admitted_shards.values() for s in ids}
        for r in art["consumption"]:
            assert set(r["shard_ids"]) <= admitted

    def test_every_batch_is_reproducible(self, art):
        s = Sampler(art["plan"], branch="main")
        for step in (0, 1, C.CRASH_AT_STEP, C.CRASH_AT_STEP + 1, C.TOTAL_STEPS - 1):
            bp = s.plan_batch(step)
            mb = materialize(bp.specs, art["store"], seq_len=art["plan"].seq_len)
            rec = art["consumption"][step]
            assert bp.batch_id == rec["batch_id"]
            assert bp.plan_hash == rec["plan_hash"]
            assert mb.content_hash() == rec["batch_hash"]

    def test_learning_joins_to_consumption(self, art):
        by_id = {r["batch_id"]: r for r in art["consumption"]}
        for lr in art["learning"]:
            cr = by_id[lr["batch_id"]]
            assert lr["consumption_record_hash"] == cr["record_hash"]
            assert lr["loss_bearing_tokens"] == cr["loss_bearing_tokens"]

    def test_loss_actually_moved(self, art):
        losses = [r["loss"] for r in art["learning"]]
        assert sum(losses[-10:]) / 10 < sum(losses[:10]) / 10, "the model learned nothing"


class TestRecovery:
    def test_orphaned_records_exist_and_were_re_executed(self, art):
        orphans = read_jsonl(C.LEDGER_DIR / "orphaned_consumption_main.jsonl")
        assert orphans, "the crash produced no orphaned records to recover from"
        steps = [r["step"] for r in art["consumption"]]
        for o in orphans:
            assert steps.count(o["step"]) == 1, \
                f"step {o['step']} was orphaned and then {steps.count(o['step'])}x re-executed"

    def test_crash_happened_where_configured(self):
        marker = json.loads((C.ARTIFACTS / "crash_marker.json").read_text())
        assert marker["step"] == C.CRASH_AT_STEP
        assert marker["signal"] == "SIGKILL"
        assert marker["consumption_records_at_crash"] > marker["learning_records_at_crash"], \
            "the crash should land between the two ledger writes"

    def test_resume_matched_the_expected_batch(self, art):
        ev = [e for e in art["events"]
              if e["event"] == "resume_next_batch_matched" and e["level"] == "PASS"]
        assert ev
        f = ev[0]["fields"]
        assert f["expected_batch_id"] == f["actual_batch_id"]
        assert f["expected_batch_hash"] == f["actual_batch_hash"]

    def test_checkpoint_pins_are_reproducible(self, art):
        s = Sampler(art["plan"], branch="main")
        checked = 0
        for p in sorted(C.CKPT_DIR.glob("ckpt_main_*.json")):
            m = CheckpointMeta.read(p)
            exp = m.expected_next_batch
            if exp.get("batch_id") is None:
                continue
            bp = s.plan_batch(exp["step"])
            mb = materialize(bp.specs, art["store"], seq_len=art["plan"].seq_len)
            assert bp.batch_id == exp["batch_id"]
            assert mb.content_hash() == exp["batch_hash"]
            checked += 1
        assert checked >= 3

    def test_checkpoint_offsets_point_at_real_chain_heads(self, art):
        for p in sorted(C.CKPT_DIR.glob("ckpt_main_*.json")):
            m = CheckpointMeta.read(p)
            off = m.ledger_offsets["consumption"]
            assert off["count"] <= len(art["consumption"])
            if off["count"]:
                assert art["consumption"][off["count"] - 1]["record_hash"] == off["head"]


class TestReplayAndFork:
    def test_replay_report_matched(self):
        rep = json.loads((C.ARTIFACTS / "replay_report_main.json").read_text())
        assert rep["all_matched"] and rep["n_mismatches"] == 0
        assert rep["n_compared"] == rep["n_steps"] > 0

    def test_replaying_a_different_interval_also_matches(self, art):
        s = Sampler(art["plan"], branch="main")
        for step in range(90, 100):
            bp = s.plan_batch(step)
            mb = materialize(bp.specs, art["store"], seq_len=art["plan"].seq_len)
            assert mb.content_hash() == art["consumption"][step]["batch_hash"]

    def test_fork_lineage_is_recorded(self):
        rep = json.loads((C.ARTIFACTS / "fork_report.json").read_text())
        assert rep["diverges_after_fork"]
        assert rep["divergent_batches"]
        forked = [CheckpointMeta.read(p) for p in sorted(C.CKPT_DIR.glob("*.json"))
                  if CheckpointMeta.read(p).parent_run_id]
        assert forked, "no checkpoint records a parent run"
        for m in forked:
            assert m.fork_from_step == C.FORK_FROM_STEP

    def test_branch_ledger_is_self_consistent(self):
        for p in C.LEDGER_DIR.glob("consumption_*.jsonl"):
            if p.stem.startswith("orphaned"):
                continue
            assert verify_chain_file(p, p.stem)["verified"]


class TestPerformance:
    def test_report_is_reconstructible(self):
        declared = json.loads((C.ARTIFACTS / "performance.json").read_text())
        got = branch_performance("main")
        want = declared["branches"]["main"]
        for key in ("n_steps", "real_tokens", "loss_bearing_tokens", "total_slots"):
            assert got[key] == want[key], key
        assert got["packing_utilization"] == pytest.approx(want["packing_utilization"])

    def test_utilisation_is_between_zero_and_one(self):
        d = json.loads((C.ARTIFACTS / "performance.json").read_text())
        for b in d["branches"].values():
            if b.get("n_steps"):
                assert 0.0 < b["packing_utilization"] <= 1.0

    def test_per_policy_breakdown_is_present(self):
        d = json.loads((C.ARTIFACTS / "performance.json").read_text())
        pol = d["branches"]["main"]["per_policy"]
        assert set(pol) == {"concat_split", "bin_pack", "single_pad"}
        # concat_split pads only the few tokens left when a window is closed
        # early to avoid emitting a stub segment (see packing.MIN_TAIL)
        assert pol["concat_split"]["packing_utilization"] > 0.999
        assert pol["single_pad"]["packing_utilization"] < pol["bin_pack"]["packing_utilization"]


class TestMixtureCompliance:
    def test_realised_shares_equal_planned_shares(self, art):
        for st in art["plan"].stages:
            counts = {l: 0 for l in C.LANE_NAMES}
            for r in art["consumption"][st.start_step:st.end_step]:
                for lane, n in r["lane_counts"].items():
                    counts[lane] += n
            total = sum(counts.values())
            for lane, planned in st.planned_shares.items():
                assert counts[lane] / total == pytest.approx(planned, abs=1e-9), \
                    f"{st.name}/{lane}"

    def test_floors_hold_in_every_stage(self, art):
        for st in art["plan"].stages:
            counts = {l: 0 for l in C.LANE_NAMES}
            for r in art["consumption"][st.start_step:st.end_step]:
                for lane, n in r["lane_counts"].items():
                    counts[lane] += n
            total = sum(counts.values())
            for lane, floor in st.floors.items():
                assert counts[lane] / total >= floor - 1e-12, f"{st.name}/{lane}"

    def test_the_alignment_stage_was_overridden(self, art):
        st = next(s for s in art["plan"].stages if s.name == "alignment")
        assert st.overrides
        assert st.resolved["prose"] == pytest.approx(st.floors["prose"])

    def test_opus_refusals_never_entered_the_stream(self, art):
        decisions = read_jsonl(C.LEDGER_DIR / "opus_decisions.jsonl")
        refused = {d["candidate_id"] for d in decisions if d["decision"] != "accept"}
        assert refused
        consumed = set()
        for r in art["consumption"]:
            consumed.update(r["shard_ids"])
        assert not (refused & consumed)
