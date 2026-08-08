"""The deterministic batch stream.

``Sampler.plan_batch(step)`` is a pure function of

    (mixture plan, packing plans, master seed, branch, step)

and nothing else.  There is no cursor, no generator state, no iterator to
fast-forward.  That single property is what makes the four hard requirements
cheap:

* **resume**  -- ask for ``plan_batch(ckpt.step + 1)`` and you are exactly where
  the crashed process would have been;
* **replay**  -- ask for ``plan_batch(k)`` for any historical ``k``;
* **fork**    -- change the branch label or the mixture and the stream diverges
  in a reproducible way;
* **audit**   -- the verifier recomputes any batch without trusting the ledger.

Within a lane, the epoch's ordering comes from a stateless permutation, so the
sequence consumed at lane-cursor ``c`` can be computed in O(1) for any ``c``
without walking the epoch.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

from . import config as C
from .mixture import MixturePlan
from .packing import MaterialisedBatch, SequenceSpec, materialize
from .util.hashing import canonical_json, sha256_bytes
from .util.rng import StatelessPermutation


@dataclasses.dataclass(frozen=True)
class BatchPlan:
    branch: str
    step: int
    batch_id: str
    stage: str
    specs: tuple[SequenceSpec, ...]
    lane_counts: dict
    epochs: dict
    plan_hash: str

    def spans(self) -> list[list[dict]]:
        return [s.spans() for s in self.specs]

    def to_dict(self) -> dict:
        return {
            "branch": self.branch,
            "step": self.step,
            "batch_id": self.batch_id,
            "stage": self.stage,
            "lane_counts": self.lane_counts,
            "epochs": self.epochs,
            "plan_hash": self.plan_hash,
            "sequences": [{"lane": s.lane, "policy": s.policy, "spans": s.spans()}
                          for s in self.specs],
        }

    def shard_ids(self) -> set[str]:
        return {g.shard_id for s in self.specs for g in s.segments}


def batch_id_for(branch: str, step: int) -> str:
    return f"{branch}-b{step:06d}"


class Sampler:
    def __init__(self, plan: MixturePlan, *, branch: str = "main",
                 seed: int | None = None):
        self.plan = plan
        self.branch = branch
        self.seed = plan.seed if seed is None else seed
        self._perm: dict[tuple[str, int], StatelessPermutation] = {}

    # -- lane epoch permutation ------------------------------------------- #
    def _permutation(self, lane: str, epoch: int) -> StatelessPermutation:
        key = (lane, epoch)
        p = self._perm.get(key)
        if p is None:
            n = len(self.plan.lane_plans[lane])
            p = StatelessPermutation(n, self.seed, "lane_order", self.branch, lane, epoch)
            self._perm[key] = p
        return p

    def sequence_for(self, lane: str, cursor: int) -> tuple[int, int]:
        """Map a lane cursor to ``(epoch, index into the lane's packing plan)``."""
        n = len(self.plan.lane_plans[lane])
        epoch, k = divmod(cursor, n)
        return epoch, self._permutation(lane, epoch)(k)

    # -- the batch stream ---------------------------------------------------- #
    def plan_batch(self, step: int) -> BatchPlan:
        if step < 0:
            raise IndexError("step must be non-negative")
        st = self.plan.stage_for_step(step)
        specs: list[SequenceSpec] = []
        lane_counts: dict[str, int] = {}
        epochs: dict[str, int] = {}

        base = step * self.plan.batch_seqs
        for j in range(self.plan.batch_seqs):
            g = base + j
            lane = self.plan.lane_at(g)
            cursor = self.plan.lane_cursor(lane, g)
            epoch, idx = self.sequence_for(lane, cursor)
            specs.append(self.plan.lane_plans[lane].sequences[idx])
            lane_counts[lane] = lane_counts.get(lane, 0) + 1
            epochs[lane] = max(epochs.get(lane, 0), epoch)

        plan_hash = sha256_bytes(canonical_json({
            "branch": self.branch,
            "step": step,
            "sequences": [s.spans() for s in specs],
        }))
        return BatchPlan(self.branch, step, batch_id_for(self.branch, step), st.name,
                         tuple(specs), dict(sorted(lane_counts.items())),
                         dict(sorted(epochs.items())), plan_hash)

    def materialize(self, bp: BatchPlan, store) -> MaterialisedBatch:
        return materialize(bp.specs, store, seq_len=self.plan.seq_len)

    # -- convenience --------------------------------------------------------- #
    def plan_range(self, start: int, end: int) -> list[BatchPlan]:
        return [self.plan_batch(s) for s in range(start, end)]

    def lane_share(self, start: int, end: int) -> dict[str, float]:
        counts: dict[str, int] = {l: 0 for l in C.LANE_NAMES}
        for step in range(start, end):
            base = step * self.plan.batch_seqs
            for j in range(self.plan.batch_seqs):
                counts[self.plan.lane_at(base + j)] += 1
        total = sum(counts.values()) or 1
        return {k: v / total for k, v in counts.items()}


def verify_no_repeat_within_epoch(sampler: Sampler, lane: str) -> dict:
    """Every index in a lane's plan must appear exactly once per epoch."""
    n = len(sampler.plan.lane_plans[lane])
    seen = [sampler.sequence_for(lane, c)[1] for c in range(n)]
    return {"lane": lane, "n": n, "unique": len(set(seen)), "is_permutation": len(set(seen)) == n}


def summarize_specs(specs: Sequence[SequenceSpec]) -> dict:
    out: dict = {}
    for s in specs:
        d = out.setdefault(s.lane, {"sequences": 0, "tokens": 0, "segments": 0})
        d["sequences"] += 1
        d["tokens"] += s.n_tokens
        d["segments"] += len(s.segments)
    return dict(sorted(out.items()))
