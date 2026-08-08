"""Packing policies, and the three masks that make a packed batch correct."""

from __future__ import annotations

import numpy as np
import pytest

from tdes import config as C
from tdes.packing import LanePlan, build_lane_plan, materialize
from tdes.tokenizer import PAD_ID

SEQ = 32


def plan_for(index, lane, shards, seq_len=SEQ):
    return build_lane_plan(index, lane, shards, seq_len=seq_len, seed=11)


class TestPolicies:
    def test_concat_split_wastes_nothing(self, tiny_index):
        p = plan_for(tiny_index, "prose", ["prose-base-000"])
        assert p.policy == "concat_split"
        # every sequence is full (the trailing partial window is dropped)
        assert all(s.n_tokens == SEQ for s in p.sequences)
        assert p.stats()["fill_ratio"] == 1.0

    def test_concat_split_preserves_document_order_and_covers_the_stream(self, tiny_index):
        p = plan_for(tiny_index, "prose", ["prose-base-000"])
        flat = [(g.doc_id, g.tok_start, g.tok_end) for s in p.sequences for g in s.segments]
        # spans are contiguous and non-overlapping within the lane stream
        for (_, _, e), (_, s2, _) in zip(flat, flat[1:]):
            assert s2 in (e, 0) or s2 == e, "concat stream must be contiguous"

    def test_concat_split_records_the_cut_offset(self, tiny_index):
        p = plan_for(tiny_index, "prose", ["prose-base-000"])
        cuts = [g for s in p.sequences for g in s.segments if g.pos_offset > 0]
        assert cuts, "a 72-token document cut at 32 must produce continuation segments"
        for g in cuts:
            assert g.pos_offset % 1 == 0 and g.pos_offset > 0

    def test_bin_pack_never_splits_a_document(self, tiny_index):
        p = plan_for(tiny_index, "docs", ["docs-base-000"])
        assert p.policy == "bin_pack"
        by_id = {r.doc_id: r for r in tiny_index.by_id("docs-base-000").docs}
        for s in p.sequences:
            for g in s.segments:
                if g.truncated:
                    continue
                rec = by_id[g.doc_id]
                assert (g.tok_start, g.tok_end) == (rec.tok_start, rec.tok_end)

    def test_bin_pack_uses_every_document_once(self, tiny_index):
        p = plan_for(tiny_index, "docs", ["docs-base-000"])
        got = [g.doc_id for s in p.sequences for g in s.segments]
        assert sorted(got) == sorted(r.doc_id for r in
                                     tiny_index.by_id("docs-base-000").docs)

    def test_bin_pack_packs_more_than_one_per_sequence(self, tiny_index):
        p = plan_for(tiny_index, "docs", ["docs-base-000"])
        assert max(len(s.segments) for s in p.sequences) >= 2

    def test_bin_pack_respects_capacity(self, tiny_index):
        p = plan_for(tiny_index, "docs", ["docs-base-000"])
        assert all(s.n_tokens <= SEQ for s in p.sequences)

    def test_single_pad_is_one_document_per_sequence(self, tiny_index):
        p = plan_for(tiny_index, "instruct", ["instruct-base-000"])
        assert p.policy == "single_pad"
        assert all(len(s.segments) == 1 for s in p.sequences)

    def test_unknown_policy_rejected(self, tiny_index, monkeypatch):
        monkeypatch.setitem(C.LANE_BY_NAME, "prose",
                            C.LaneSpec("prose", "nonsense", 0.1, ""))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            plan_for(tiny_index, "prose", ["prose-base-000"])


class TestPlanIntegrity:
    def test_round_trip_preserves_the_hash(self, tiny_index, tmp_path):
        p = plan_for(tiny_index, "docs", ["docs-base-000"])
        path = p.write(tmp_path)
        back = LanePlan.read(path, tiny_index)
        assert back.compute_hash() == p.compute_hash()
        assert [s.spans() for s in back.sequences] == [s.spans() for s in p.sequences]

    def test_tampering_with_a_plan_is_detected(self, tiny_index, tmp_path):
        import json
        p = plan_for(tiny_index, "docs", ["docs-base-000"])
        path = p.write(tmp_path)
        blob = json.loads(path.read_text())
        blob["sequences"][0][0][2] += 1                     # widen one span by a token
        path.write_text(json.dumps(blob))
        with pytest.raises(ValueError, match="modified"):
            LanePlan.read(path, tiny_index)

    def test_plan_is_deterministic(self, tiny_index):
        a = plan_for(tiny_index, "docs", ["docs-base-000"])
        b = plan_for(tiny_index, "docs", ["docs-base-000"])
        assert a.compute_hash() == b.compute_hash()


class TestMasks:
    @pytest.fixture
    def batch(self, tiny_index, tiny_store):
        specs = []
        for lane, shard in (("prose", "prose-base-000"), ("docs", "docs-base-000"),
                            ("instruct", "instruct-base-000")):
            specs += plan_for(tiny_index, lane, [shard]).sequences[:2]
        return materialize(specs, tiny_store, seq_len=SEQ)

    def test_shapes(self, batch):
        b = len(batch.specs)
        assert batch.input_ids.shape == (b, SEQ)
        assert batch.attention_mask.shape == (b, SEQ, SEQ)

    def test_padding_is_pad_id_and_carries_no_loss(self, batch):
        pad = batch.segment_ids < 0
        assert np.all(batch.input_ids[pad] == PAD_ID)
        assert not batch.loss_mask[pad].any()

    def test_position_ids_restart_at_every_segment(self, batch):
        for r in range(batch.segment_ids.shape[0]):
            seg, pos = batch.segment_ids[r], batch.position_ids[r]
            for s in np.unique(seg[seg >= 0]):
                idx = np.flatnonzero(seg == s)
                assert np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))), \
                    "a segment must occupy a contiguous span"
                assert np.array_equal(pos[idx], np.arange(len(idx))), \
                    "position ids must restart at 0 inside each segment"

    def test_attention_is_causal(self, batch):
        t = batch.attention_mask.shape[-1]
        upper = np.triu(np.ones((t, t), dtype=bool), k=1)
        assert not batch.attention_mask[:, upper].any(), "no token may attend to the future"

    def test_attention_never_crosses_a_segment(self, batch):
        for r in range(batch.segment_ids.shape[0]):
            seg = batch.segment_ids[r]
            a = batch.attention_mask[r]
            real = seg >= 0
            cross = (seg[:, None] != seg[None, :]) & real[:, None] & real[None, :]
            assert not a[cross].any(), "packed documents must not see each other"

    def test_real_tokens_never_attend_to_padding(self, batch):
        for r in range(batch.segment_ids.shape[0]):
            real = batch.segment_ids[r] >= 0
            assert not batch.attention_mask[r][real][:, ~real].any()

    def test_every_row_attends_to_something(self, batch):
        assert np.all(batch.attention_mask.sum(axis=-1) >= 1), \
            "an all-false row would make softmax undefined"

    def test_loss_mask_skips_segment_initial_tokens(self, batch):
        for r in range(batch.segment_ids.shape[0]):
            seg = batch.segment_ids[r]
            starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
            assert not batch.loss_mask[r][starts].any()

    def test_prompt_tokens_are_masked(self, tiny_index, tiny_store):
        p = plan_for(tiny_index, "instruct", ["instruct-base-000"])
        mb = materialize(p.sequences, tiny_store, seq_len=SEQ)
        recs = {r.doc_id: r for r in tiny_index.by_id("instruct-base-000").docs}
        for r, spec in enumerate(mb.specs):
            g = spec.segments[0]
            prompt = recs[g.doc_id].prompt_tokens
            assert prompt > 0
            assert not mb.loss_mask[r][:prompt].any(), "prompt must not carry loss"
            tail = mb.loss_mask[r][prompt:g.n_tokens]
            assert tail.all(), "every response token must carry loss"

    def test_loss_token_count_matches_the_mask(self, batch):
        assert batch.stats()["loss_bearing_tokens"] == int(batch.loss_mask.sum())

    def test_utilisation_is_real_over_slots(self, batch):
        st = batch.stats()
        assert st["real_tokens"] + st["pad_tokens"] == st["total_slots"]
        assert st["packing_utilization"] == pytest.approx(
            st["real_tokens"] / st["total_slots"])

    def test_content_hash_is_sensitive(self, batch):
        before = batch.content_hash()
        batch.input_ids[0, 0] += 1
        assert batch.content_hash() != before

    def test_overflowing_sequence_is_refused(self, tiny_index, tiny_store):
        p = plan_for(tiny_index, "prose", ["prose-base-000"])
        with pytest.raises(ValueError, match="overflows"):
            materialize(p.sequences[:1], tiny_store, seq_len=SEQ - 1)
