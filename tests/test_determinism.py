"""The property everything else rests on: the batch stream is a pure function."""

from __future__ import annotations

import pytest

from tdes import config as C
from tdes.mixture import build_pattern, compile_mixture, largest_remainder
from tdes.opus import resolve_stage_weights
from tdes.sampler import Sampler
from tdes.util.rng import StatelessPermutation, derive, derive_unit


@pytest.fixture
def plan(tiny_index, train_lane_shards):
    res = [resolve_stage_weights(s) for s in C.STAGES]
    return compile_mixture(tiny_index, train_lane_shards, res, seq_len=32)


class TestStatelessPermutation:
    @pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 17, 64, 100, 211, 1024])
    def test_is_a_bijection(self, n):
        p = StatelessPermutation(n, 1234, "lane", 0)
        seen = [p(i) for i in range(n)]
        assert sorted(seen) == list(range(n)), f"not a permutation for n={n}"

    def test_epochs_differ(self):
        a = [StatelessPermutation(50, 7, "prose", 0)(i) for i in range(50)]
        b = [StatelessPermutation(50, 7, "prose", 1)(i) for i in range(50)]
        assert a != b, "consecutive epochs must not reuse the same ordering"
        assert sorted(b) == list(range(50))

    def test_seek_is_free(self):
        p = StatelessPermutation(1000, 99, "x")
        assert p(937) == p(937)                      # no hidden state
        assert p(0) != p(1) or p.n == 1

    def test_out_of_range_raises(self):
        p = StatelessPermutation(10, 1)
        with pytest.raises(IndexError):
            p(10)


class TestDerive:
    def test_stable_across_calls(self):
        assert derive(5, "a", 1) == derive(5, "a", 1)

    def test_sensitive_to_every_label(self):
        assert derive(5, "a", 1) != derive(5, "a", 2)
        assert derive(5, "a", 1) != derive(6, "a", 1)
        assert derive(5, "a") != derive(5, "b")

    def test_unit_in_range(self):
        for i in range(200):
            assert 0.0 <= derive_unit(1, i) < 1.0


class TestApportionment:
    def test_counts_sum_exactly(self):
        w = {"prose": 0.37, "code": 0.31, "docs": 0.22, "instruct": 0.10}
        for period in (10, 25, 80, 97, 1000):
            counts = largest_remainder(w, period)
            assert sum(counts.values()) == period

    def test_pattern_honours_counts(self):
        counts = {"a": 3, "b": 5, "c": 2}
        pat = build_pattern(counts, 10)
        assert len(pat) == 10
        for k, n in counts.items():
            assert pat.count(k) == n

    def test_pattern_is_interleaved_not_blocked(self):
        counts = {"a": 4, "b": 4}
        pat = build_pattern(counts, 8)
        runs = max(len(list(g)) for g in _runs(pat))
        assert runs <= 2, f"lanes should be spread, got {pat}"

    def test_pattern_is_deterministic(self):
        counts = {"a": 7, "b": 11, "c": 2}
        assert build_pattern(counts, 20) == build_pattern(counts, 20)


def _runs(seq):
    import itertools
    return [list(g) for _, g in itertools.groupby(seq)]


class TestSamplerPurity:
    def test_two_samplers_agree(self, plan, tiny_store):
        a, b = Sampler(plan, branch="main"), Sampler(plan, branch="main")
        for step in (0, 1, 17, 40, 79, 80, 119):
            pa, pb = a.plan_batch(step), b.plan_batch(step)
            assert pa.plan_hash == pb.plan_hash
            assert pa.batch_id == pb.batch_id
            assert [s.spans() for s in pa.specs] == [s.spans() for s in pb.specs]

    def test_access_order_does_not_matter(self, plan):
        forward = Sampler(plan)
        backward = Sampler(plan)
        fwd = {s: forward.plan_batch(s).plan_hash for s in range(0, 30)}
        bwd = {s: backward.plan_batch(s).plan_hash for s in reversed(range(0, 30))}
        assert fwd == bwd

    def test_seek_matches_sequential(self, plan):
        s = Sampler(plan)
        assert s.plan_batch(97).plan_hash == Sampler(plan).plan_batch(97).plan_hash

    def test_branch_changes_the_stream(self, plan):
        main = Sampler(plan, branch="main").plan_batch(41)
        fork = Sampler(plan, branch="exp").plan_batch(41)
        assert main.batch_id != fork.batch_id
        assert main.plan_hash != fork.plan_hash

    def test_materialisation_is_stable(self, plan, tiny_store):
        s = Sampler(plan)
        bp = s.plan_batch(12)
        h1 = s.materialize(bp, tiny_store).content_hash()
        h2 = Sampler(plan).materialize(Sampler(plan).plan_batch(12),
                                       tiny_store).content_hash()
        assert h1 == h2


class TestLaneCursor:
    def test_closed_form_matches_brute_force(self, plan):
        """``lane_cursor`` is O(1); check it against actually counting."""
        counts = {l: 0 for l in C.LANE_NAMES}
        for g in range(0, C.TOTAL_STEPS * C.BATCH_SEQS, 7):
            for lane in C.LANE_NAMES:
                assert plan.lane_cursor(lane, g) == counts[lane], (lane, g)
            for gg in range(g, min(g + 7, C.TOTAL_STEPS * C.BATCH_SEQS)):
                counts[plan.lane_at(gg)] += 1

    def test_cursor_is_monotone(self, plan):
        prev = {l: 0 for l in C.LANE_NAMES}
        for g in range(0, 400):
            for lane in C.LANE_NAMES:
                cur = plan.lane_cursor(lane, g)
                assert cur >= prev[lane]
                prev[lane] = cur

    def test_every_slot_has_exactly_one_lane(self, plan):
        total = C.TOTAL_STEPS * C.BATCH_SEQS
        s = sum(plan.lane_cursor(l, total) for l in C.LANE_NAMES)
        assert s == total
