"""A deliberately small decoder-only transformer.

The model exists to make the data system's claims meaningful -- a loss trace has
to come from somewhere -- not to be good.  What matters here is that it consumes
exactly the masks the packer produced:

* ``attention_mask`` is a per-sequence ``(T, T)`` boolean block-diagonal causal
  mask, so packed documents cannot see each other;
* ``position_ids`` are segment-local, so a packed document's first token is at
  position zero regardless of where it sits in the sequence;
* the loss is reduced over ``loss_mask`` only, so padding and prompt prefixes
  contribute nothing to the gradient.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float):
        super().__init__()
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(d, dim=2)
        q = q.view(b, t, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int = C.VOCAB_SIZE, d_model: int = C.D_MODEL,
                 n_layer: int = C.N_LAYER, n_head: int = C.N_HEAD,
                 max_pos: int = C.SEQ_LEN, dropout: float = C.DROPOUT):
        super().__init__()
        self.max_pos = max_pos
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_pos, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight            # tied embeddings
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        pos = position_ids.clamp(max=self.max_pos - 1)
        x = self.tok(input_ids) + self.pos(pos)
        mask = attention_mask.unsqueeze(1)            # (B, 1, T, T)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln_f(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def masked_loss(logits: torch.Tensor, input_ids: torch.Tensor, loss_mask: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross entropy over loss-bearing target positions only.

    Returns ``(mean_loss, per_sequence_loss, per_token_loss)``.  ``loss_mask[i]``
    means "token *i* is a target", so the prediction that produces it is at
    position ``i - 1``.
    """
    pred = logits[:, :-1, :]
    target = input_ids[:, 1:]
    mask = loss_mask[:, 1:].to(pred.dtype)

    flat = F.cross_entropy(
        pred.reshape(-1, pred.size(-1)), target.reshape(-1), reduction="none"
    ).view(target.shape)
    tok_loss = flat * mask

    per_seq_tokens = mask.sum(dim=1)
    per_seq = tok_loss.sum(dim=1) / per_seq_tokens.clamp(min=1.0)
    total_tokens = mask.sum()
    mean = tok_loss.sum() / total_tokens.clamp(min=1.0)
    return mean, per_seq, tok_loss


def lr_at(step: int, base: float = C.LEARNING_RATE, warmup: int = C.WARMUP_STEPS,
          total: int = C.TOTAL_STEPS) -> float:
    """Linear warmup then cosine decay -- a pure function of the step."""
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
