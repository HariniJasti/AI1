"""The model must actually honour the masks the packer produced."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tdes import config as C
from tdes.model import TinyGPT, lr_at, masked_loss

T = 16
V = 64


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return TinyGPT(vocab_size=V, d_model=32, n_layer=2, n_head=2, max_pos=T, dropout=0.0).eval()


def _two_segment_batch(split: int = 8):
    """One sequence packing two documents: [0, split) and [split, T)."""
    ids = torch.arange(1, T + 1).unsqueeze(0) % V
    seg = torch.zeros(1, T, dtype=torch.long)
    seg[0, split:] = 1
    pos = torch.cat([torch.arange(split), torch.arange(T - split)]).unsqueeze(0)
    same = seg[:, :, None] == seg[:, None, :]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool)).unsqueeze(0)
    attn = same & causal
    return ids, pos, attn, seg


class TestAttentionIsolation:
    def test_a_packed_document_cannot_see_the_other(self, model):
        ids, pos, attn, _ = _two_segment_batch()
        with torch.no_grad():
            before = model(ids, pos, attn)
            ids2 = ids.clone()
            ids2[0, 12] = (ids2[0, 12] + 7) % V        # edit the second document
            after = model(ids2, pos, attn)
        assert torch.allclose(before[0, :8], after[0, :8], atol=1e-6), \
            "changing document B changed document A's logits: attention leaked"
        assert not torch.allclose(before[0, 12:], after[0, 12:], atol=1e-6)

    def test_without_the_mask_the_leak_appears(self, model):
        """Control: with a plain causal mask the same edit does propagate.

        This is what makes the previous test meaningful rather than vacuous.
        """
        ids, pos, _, _ = _two_segment_batch()
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool)).unsqueeze(0)
        with torch.no_grad():
            before = model(ids, pos, causal)
            ids2 = ids.clone()
            ids2[0, 4] = (ids2[0, 4] + 7) % V
            after = model(ids2, pos, causal)
        assert not torch.allclose(before[0, 8:], after[0, 8:], atol=1e-6)

    def test_future_tokens_never_influence_the_past(self, model):
        ids, pos, attn, _ = _two_segment_batch()
        with torch.no_grad():
            before = model(ids, pos, attn)
            ids2 = ids.clone()
            ids2[0, -1] = (ids2[0, -1] + 3) % V
            after = model(ids2, pos, attn)
        assert torch.allclose(before[0, :-1], after[0, :-1], atol=1e-6)


class TestMaskedLoss:
    def test_masked_targets_do_not_contribute(self):
        torch.manual_seed(1)
        logits = torch.randn(2, T, V)
        ids = torch.randint(0, V, (2, T))
        mask = torch.ones(2, T, dtype=torch.long)
        mask[:, :5] = 0
        loss_a, _, _ = masked_loss(logits, ids, mask)
        ids2 = ids.clone()
        ids2[:, 1:4] = (ids2[:, 1:4] + 1) % V          # change only masked targets
        loss_b, _, _ = masked_loss(logits, ids2, mask)
        assert torch.allclose(loss_a, loss_b)

    def test_unmasked_targets_do_contribute(self):
        torch.manual_seed(2)
        logits = torch.randn(1, T, V)
        ids = torch.randint(0, V, (1, T))
        mask = torch.ones(1, T, dtype=torch.long)
        mask[0, 0] = 0
        a, _, _ = masked_loss(logits, ids, mask)
        ids2 = ids.clone()
        ids2[0, -1] = (ids2[0, -1] + 1) % V
        b, _, _ = masked_loss(logits, ids2, mask)
        assert not torch.allclose(a, b)

    def test_mean_is_the_token_weighted_average(self):
        torch.manual_seed(3)
        logits = torch.randn(3, T, V)
        ids = torch.randint(0, V, (3, T))
        mask = torch.zeros(3, T, dtype=torch.long)
        mask[0, 1:6] = 1
        mask[1, 1:12] = 1
        mask[2, 4:5] = 1
        mean, per_seq, _ = masked_loss(logits, ids, mask)
        counts = mask[:, 1:].sum(dim=1).float()
        assert torch.allclose(mean, (per_seq * counts).sum() / counts.sum(), atol=1e-5)

    def test_all_masked_is_finite(self):
        logits = torch.randn(1, T, V)
        ids = torch.randint(0, V, (1, T))
        mean, per_seq, _ = masked_loss(logits, ids, torch.zeros(1, T, dtype=torch.long))
        assert torch.isfinite(mean) and float(mean) == 0.0


class TestSchedule:
    def test_warmup_then_decay(self):
        vals = [lr_at(s, base=1e-3, warmup=10, total=100) for s in range(100)]
        assert vals[0] < vals[5] < vals[9]              # warmup rises
        assert vals[9] == pytest.approx(1e-3)
        assert vals[-1] < vals[20]                      # then decays
        assert all(v >= 0 for v in vals)

    def test_is_a_pure_function_of_the_step(self):
        assert lr_at(37) == lr_at(37)


class TestModelShape:
    def test_forward_shape_and_tied_head(self, model):
        ids, pos, attn, _ = _two_segment_batch()
        with torch.no_grad():
            out = model(ids, pos, attn)
        assert out.shape == (1, T, V)
        assert model.head.weight is model.tok.weight

    def test_positions_are_clamped_not_crashed(self, model):
        ids, _, attn, _ = _two_segment_batch()
        pos = torch.full((1, T), T + 100, dtype=torch.long)
        with torch.no_grad():
            model(ids, pos, attn)                       # must not raise

    def test_config_model_is_small(self):
        m = TinyGPT()
        assert m.n_params() < 5_000_000
        assert C.SEQ_LEN == m.max_pos
