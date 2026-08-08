"""Firewall, protected floors and the OPUS decision cascade."""

from __future__ import annotations

import pytest

from tdes import config as C
from tdes.firewall import Firewall, FirewallViolation
from tdes.opus import (CANDIDATE_BUDGET_FRAC, QUALITY_DEFER, Opus,
                       resolve_stage_weights, score_shard)


class TestFirewall:
    def test_holdout_shards_are_never_admissible(self, tiny_index):
        fw = Firewall(tiny_index)
        out = fw.admissible_shards(tiny_index.shards)
        assert all(s.split == "train" for s in out)
        assert "prose-eval-000" not in {s.shard_id for s in out}
        assert any(b["shard_id"] == "prose-eval-000" for b in fw.blocked)

    def test_structural_probe_blocks_everything_it_tries(self, tiny_index):
        fw = Firewall(tiny_index)
        probe = fw.probe_structural()
        assert probe["attempted"] > 0
        assert probe["blocked"] == probe["attempted"]
        assert probe["survivors"] == []

    def test_runtime_assertion_raises_on_holdout(self, tiny_index):
        fw = Firewall(tiny_index)
        admitted = {s.shard_id for s in tiny_index.shards if s.split == "train"}
        with pytest.raises(FirewallViolation, match="held-out"):
            fw.assert_batch_clean(["prose-eval-000"], admitted, where="test")

    def test_runtime_assertion_raises_on_unadmitted(self, tiny_index):
        fw = Firewall(tiny_index)
        with pytest.raises(FirewallViolation, match="never admitted"):
            fw.assert_batch_clean(["prose-base-000"], set(), where="test")

    def test_clean_batch_passes(self, tiny_index):
        fw = Firewall(tiny_index)
        admitted = {s.shard_id for s in tiny_index.shards if s.split == "train"}
        fw.assert_batch_clean(sorted(admitted), admitted, where="test")

    def test_contamination_is_found_by_content_hash(self, tiny_index, shard_dir):
        """A train shard that repeats a held-out document must be flagged."""
        import dataclasses
        held = tiny_index.by_id("prose-eval-000").docs[0]
        victim = tiny_index.by_id("prose-base-000")
        victim.docs[0] = dataclasses.replace(victim.docs[0],
                                             content_sha256=held.content_sha256)
        fw = Firewall(tiny_index)
        hits = fw.scan_contamination(tiny_index.shards)
        assert "prose-base-000" in hits
        assert hits["prose-base-000"][0]["content_sha256"] == held.content_sha256

    def test_clean_corpus_has_no_contamination(self, tiny_index):
        fw = Firewall(tiny_index)
        assert fw.scan_contamination(tiny_index.shards) == {}


class TestProtectedFloors:
    def test_a_compliant_stage_is_untouched(self):
        st = C.STAGES[0]
        r = resolve_stage_weights(st)
        assert r.overrides == []
        for lane in C.LANE_NAMES:
            assert r.resolved[lane] == pytest.approx(st.raw_weights[lane])

    def test_a_violating_stage_is_raised_to_the_floor(self):
        st = next(s for s in C.STAGES if s.name == "alignment")
        r = resolve_stage_weights(st)
        assert r.overrides, "the alignment stage must trip the prose floor"
        assert r.resolved["prose"] == pytest.approx(C.LANE_BY_NAME["prose"].protected_floor)
        assert r.requested["prose"] < C.LANE_BY_NAME["prose"].protected_floor

    def test_resolution_still_sums_to_one(self):
        for st in C.STAGES:
            assert sum(resolve_stage_weights(st).resolved.values()) == pytest.approx(1.0)

    def test_no_lane_ends_below_its_floor(self):
        for st in C.STAGES:
            r = resolve_stage_weights(st)
            for lane in C.LANE_NAMES:
                assert r.resolved[lane] >= C.LANE_BY_NAME[lane].protected_floor - 1e-12

    def test_relative_order_of_unpinned_lanes_is_preserved(self):
        st = next(s for s in C.STAGES if s.name == "alignment")
        r = resolve_stage_weights(st)
        free = [l for l in C.LANE_NAMES if l != "prose"]
        by_req = sorted(free, key=lambda l: -st.raw_weights[l])
        by_res = sorted(free, key=lambda l: -r.resolved[l])
        assert by_req == by_res

    def test_impossible_floors_are_rejected(self, monkeypatch):
        greedy = tuple(C.LaneSpec(l.name, l.packing_policy, 0.40, l.description)
                       for l in C.LANES)
        monkeypatch.setattr(C, "LANES", greedy)
        monkeypatch.setattr(C, "LANE_BY_NAME", {l.name: l for l in greedy})
        with pytest.raises(ValueError, match="exceed"):
            resolve_stage_weights(C.STAGES[2])


class TestOpusCascade:
    @pytest.fixture
    def opus(self, tiny_index, tiny_store):
        return Opus(tiny_index, tiny_store, Firewall(tiny_index))

    def _review(self, opus, candidates, budget_scale=1.0):
        demand = {l: int(200_000 * budget_scale) for l in C.LANE_NAMES}
        return opus.review_candidates(candidates, requested_demand=demand,
                                      floor_demand=demand)

    def test_every_candidate_gets_exactly_one_decision(self, opus, tiny_index):
        cands = [s.shard_id for s in tiny_index.shards if s.split == "train"]
        decisions = self._review(opus, cands)
        assert len(decisions) == len(cands)
        assert sorted(d.candidate_id for d in decisions) == sorted(cands)

    def test_holdout_candidate_is_rejected(self, opus):
        d = self._review(opus, ["prose-eval-000"])[0]
        assert d.decision == "reject" and d.rule == "split_not_train"

    def test_tokenizer_mismatch_is_rejected(self, tiny_index, tiny_store):
        tiny_index.by_id("code-base-000").tokenizer_hash = "z" * 64
        tiny_index.by_id("code-base-000").manifest_hash = \
            tiny_index.by_id("code-base-000").compute_hash()
        o = Opus(tiny_index, tiny_store, Firewall(tiny_index))
        d = self._review(o, ["code-base-000"])[0]
        assert d.decision == "reject" and d.rule == "tokenizer_hash_mismatch"

    def test_contaminated_candidate_is_rejected(self, tiny_index, tiny_store):
        import dataclasses
        held = tiny_index.by_id("prose-eval-000").docs[0]
        victim = tiny_index.by_id("docs-base-000")
        victim.docs[0] = dataclasses.replace(victim.docs[0],
                                             content_sha256=held.content_sha256)
        victim.manifest_hash = victim.compute_hash()
        o = Opus(tiny_index, tiny_store, Firewall(tiny_index))
        d = self._review(o, ["docs-base-000"])[0]
        assert d.decision == "reject" and d.rule == "holdout_contamination"

    def test_budget_exhaustion_defers(self, opus, tiny_index):
        cands = [s.shard_id for s in tiny_index.shards
                 if s.split == "train" and s.lane in ("prose", "code")]
        demand = {l: 1 for l in C.LANE_NAMES}          # a budget of ~0 tokens
        decisions = opus.review_candidates(cands, requested_demand=demand,
                                           floor_demand=demand)
        assert any(d.rule == "lane_budget_exhausted" for d in decisions)

    def test_floor_override_promotes_a_deferred_candidate(self, opus, tiny_index):
        """A floor demand above the ordinary budget must reopen deferrals."""
        cands = [s.shard_id for s in tiny_index.shards
                 if s.split == "train" and s.lane == "docs"]
        tight = {l: 1 for l in C.LANE_NAMES}
        generous = {l: int(10_000 / CANDIDATE_BUDGET_FRAC) for l in C.LANE_NAMES}
        decisions = opus.review_candidates(cands, requested_demand=tight,
                                           floor_demand=generous)
        promoted = [d for d in decisions if d.override == "protected_floor"]
        assert promoted, "the floor requirement should have promoted a deferral"
        for d in promoted:
            assert d.decision == "accept"
            assert d.prior_decision == "defer"
            assert d.prior_rule == "lane_budget_exhausted"
            assert "protected-floor" in d.rationale

    def test_decisions_carry_a_rule_and_a_rationale(self, opus, tiny_index):
        for d in self._review(opus, [s.shard_id for s in tiny_index.shards]):
            assert d.rule and d.rationale and d.policy_version == C.POLICY_VERSION

    def test_summary_counts_add_up(self, opus, tiny_index):
        decisions = self._review(opus, [s.shard_id for s in tiny_index.shards])
        s = opus.summary()
        assert sum(s["counts"].values()) == len(decisions)

    def test_accepted_and_refused_partition_the_candidates(self, opus, tiny_index):
        cands = [s.shard_id for s in tiny_index.shards]
        self._review(opus, cands)
        assert set(opus.accepted_ids()) | set(opus.refused_ids()) == set(cands)
        assert not set(opus.accepted_ids()) & set(opus.refused_ids())


class TestQualityScoring:
    def test_score_is_bounded_and_deterministic(self, tiny_index, tiny_store):
        for sid in ("prose-base-000", "docs-base-000"):
            m = tiny_index.by_id(sid)
            a = score_shard(m, tiny_store.array(sid))
            b = score_shard(m, tiny_store.array(sid))
            assert a == b
            assert 0.0 <= a["score"] <= 1.0

    def test_repetitive_data_scores_lower(self, tiny_index, tiny_store):
        import numpy as np
        m = tiny_index.by_id("prose-base-000")
        varied = score_shard(m, np.asarray(tiny_store.array("prose-base-000")))
        repetitive = score_shard(m, np.tile(np.arange(4), 400))
        assert repetitive["score"] < varied["score"]
        assert repetitive["dup_8gram_ratio"] > varied["dup_8gram_ratio"]

    def test_threshold_ordering(self):
        from tdes.opus import QUALITY_REJECT
        assert 0.0 < QUALITY_REJECT < QUALITY_DEFER < 1.0
