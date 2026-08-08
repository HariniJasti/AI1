"""Curriculum compilation: stages -> lane weights -> an exact, seekable schedule.

The scheduling unit is the **sequence slot**, not the token: a batch of
``BATCH_SEQS`` sequences is filled lane by lane according to a repeating
apportionment pattern.  Token-level shares are reported alongside, but the
quantity the mixture *controls* -- and the quantity the audit checks exactly --
is the share of sequence slots.

Two properties make the rest of the system work:

* **Exactness.**  Weights are converted to integer slot counts per period with
  the largest-remainder method, then spread smoothly inside the period.  Over a
  whole stage the realised share therefore equals the planned share exactly, not
  approximately.

* **Seekability.**  ``lane_at(g)`` and ``lane_cursor(lane, g)`` are closed-form
  functions of the global sequence index ``g``.  Nothing has to be replayed to
  learn which document sequence belongs at step 10 000.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Sequence

from . import config as C
from .manifest import ManifestIndex
from .opus import StageResolution
from .packing import LanePlan, build_lane_plan
from .util.hashing import canonical_json, sha256_bytes

MIXTURE_SCHEMA = "tdes-mixture-plan-1"


def largest_remainder(weights: dict[str, float], total: int) -> dict[str, int]:
    """Apportion ``total`` integer slots to lanes, summing exactly to ``total``."""
    keys = sorted(weights)
    exact = {k: weights[k] * total for k in keys}
    base = {k: int(exact[k]) for k in keys}
    left = total - sum(base.values())
    order = sorted(keys, key=lambda k: (-(exact[k] - base[k]), k))
    for k in order[:left]:
        base[k] += 1
    return base


def build_pattern(counts: dict[str, int], period: int) -> list[str]:
    """Spread each lane's slots evenly across the period (smooth interleave).

    A credit scheme: every slot each lane earns ``count/period`` credit, the
    lane with the most credit takes the slot and pays one credit.  Ties break on
    the lane name, so the pattern is fully determined by ``counts``.
    """
    lanes = sorted(counts)
    credit = {k: 0.0 for k in lanes}
    out: list[str] = []
    for _ in range(period):
        for k in lanes:
            credit[k] += counts[k] / period
        pick = max(lanes, key=lambda k: (round(credit[k], 12), k))
        credit[pick] -= 1.0
        out.append(pick)
    return out


@dataclasses.dataclass
class StagePlan:
    name: str
    start_step: int
    end_step: int
    requested: dict
    resolved: dict
    floors: dict
    overrides: list
    period: int
    counts: dict
    pattern: list[str]

    @property
    def n_seqs(self) -> int:
        return (self.end_step - self.start_step) * C.BATCH_SEQS

    @property
    def planned_shares(self) -> dict:
        return {k: v / self.period for k, v in sorted(self.counts.items())}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "requested_weights": self.requested,
            "resolved_weights": self.resolved,
            "protected_floors": self.floors,
            "floor_overrides": self.overrides,
            "period": self.period,
            "slot_counts": self.counts,
            "planned_shares": self.planned_shares,
            "pattern": self.pattern,
        }


@dataclasses.dataclass
class MixturePlan:
    schema: str
    stages: list[StagePlan]
    lane_plans: dict          # lane -> LanePlan
    admitted_shards: dict     # lane -> [shard_id]
    seed: int
    seq_len: int
    batch_seqs: int
    config_hash: str
    plan_hash: str = ""

    # -- prefix tables (built lazily, pure functions of the pattern) --------- #
    def __post_init__(self) -> None:
        self._prefix: dict[str, list[dict[str, int]]] = {}
        for st in self.stages:
            table = [{l: 0 for l in C.LANE_NAMES}]
            for lane in st.pattern:
                nxt = dict(table[-1])
                nxt[lane] += 1
                table.append(nxt)
            self._prefix[st.name] = table

    # -- schedule queries ----------------------------------------------------- #
    def stage_for_step(self, step: int) -> StagePlan:
        for st in self.stages:
            if st.start_step <= step < st.end_step:
                return st
        raise IndexError(f"step {step} is outside the compiled curriculum "
                         f"(0..{self.stages[-1].end_step - 1})")

    def lane_at(self, g: int) -> str:
        """Lane assigned to global sequence slot ``g``."""
        step = g // self.batch_seqs
        st = self.stage_for_step(step)
        local = g - st.start_step * self.batch_seqs
        return st.pattern[local % st.period]

    def lane_cursor(self, lane: str, g: int) -> int:
        """How many sequences of ``lane`` were scheduled strictly before slot ``g``."""
        total = 0
        for st in self.stages:
            lo = st.start_step * self.batch_seqs
            hi = st.end_step * self.batch_seqs
            if g <= lo:
                break
            span = min(g, hi) - lo
            full, rem = divmod(span, st.period)
            total += full * st.counts[lane]
            total += self._prefix[st.name][rem][lane]
        return total

    # -- serialisation --------------------------------------------------------- #
    def body(self) -> dict:
        return {
            "schema": self.schema,
            "seed": self.seed,
            "seq_len": self.seq_len,
            "batch_seqs": self.batch_seqs,
            "config_hash": self.config_hash,
            "admitted_shards": {k: sorted(v) for k, v in sorted(self.admitted_shards.items())},
            "lane_plans": {lane: {"plan_hash": p.plan_hash or p.compute_hash(),
                                  "policy": p.policy,
                                  "n_sequences": len(p),
                                  "shard_ids": p.shard_ids}
                           for lane, p in sorted(self.lane_plans.items())},
            "stages": [s.to_dict() for s in self.stages],
        }

    def compute_hash(self) -> str:
        return sha256_bytes(canonical_json(self.body()))

    def write(self, out_dir: pathlib.Path) -> pathlib.Path:
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in self.lane_plans.values():
            p.write(out_dir)
        self.plan_hash = self.compute_hash()
        d = self.body()
        d["plan_hash"] = self.plan_hash
        path = out_dir / "mixture_plan.json"
        path.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
        return path

    @staticmethod
    def read(out_dir: pathlib.Path, index: ManifestIndex) -> "MixturePlan":
        out_dir = pathlib.Path(out_dir)
        d = json.loads((out_dir / "mixture_plan.json").read_text(encoding="utf-8"))
        lane_plans = {lane: LanePlan.read(out_dir / f"packing_plan_{lane}.json", index)
                      for lane in d["lane_plans"]}
        stages = [StagePlan(
            name=s["name"], start_step=s["start_step"], end_step=s["end_step"],
            requested=s["requested_weights"], resolved=s["resolved_weights"],
            floors=s["protected_floors"], overrides=s["floor_overrides"],
            period=s["period"], counts=s["slot_counts"], pattern=s["pattern"],
        ) for s in d["stages"]]
        plan = MixturePlan(d["schema"], stages, lane_plans, d["admitted_shards"],
                           d["seed"], d["seq_len"], d["batch_seqs"], d["config_hash"],
                           d.get("plan_hash", ""))
        if plan.plan_hash and plan.plan_hash != plan.compute_hash():
            raise ValueError("mixture plan hash mismatch: the plan was modified")
        for lane, meta in d["lane_plans"].items():
            if lane_plans[lane].compute_hash() != meta["plan_hash"]:
                raise ValueError(f"packing plan for lane {lane} does not match the mixture plan")
        return plan


# --------------------------------------------------------------------------- #


def compile_mixture(index: ManifestIndex, admitted_shards: dict[str, list[str]],
                    resolutions: Sequence[StageResolution], *, seed: int = C.MASTER_SEED,
                    period: int = C.APPORTION_PERIOD, seq_len: int = C.SEQ_LEN,
                    log=None) -> MixturePlan:
    stage_plans: list[StagePlan] = []
    res_by_name = {r.stage: r for r in resolutions}
    for stage in C.STAGES:
        r = res_by_name[stage.name]
        counts = largest_remainder(r.resolved, period)
        pattern = build_pattern(counts, period)
        sp = StagePlan(stage.name, stage.start_step, stage.end_step,
                       r.requested, r.resolved, r.floors, r.overrides,
                       period, counts, pattern)
        stage_plans.append(sp)
        if log:
            for ov in r.overrides:
                log.pas("protected_floor_enforced", stage=stage.name, lane=ov["lane"],
                        requested=ov["requested_share"], floor=ov["protected_floor"])
            log.info("stage_compiled", stage=stage.name,
                     steps=f"{stage.start_step}-{stage.end_step}",
                     planned_shares={k: round(v, 4) for k, v in sp.planned_shares.items()},
                     slot_counts=sp.counts)

    lane_plans = {lane: build_lane_plan(index, lane, admitted_shards[lane],
                                       seq_len=seq_len, seed=seed)
                  for lane in C.LANE_NAMES}
    if log:
        for lane, p in lane_plans.items():
            st = p.stats()
            log.info("packing_plan_built", lane=lane, policy=st["policy"],
                     sequences=st["n_sequences"], fill=round(st["fill_ratio"], 4),
                     mean_segments=round(st["mean_segments_per_sequence"], 3),
                     plan_hash=st["plan_hash"][:12])

    plan = MixturePlan(
        schema=MIXTURE_SCHEMA,
        stages=stage_plans,
        lane_plans=lane_plans,
        admitted_shards={k: sorted(v) for k, v in admitted_shards.items()},
        seed=seed,
        seq_len=seq_len,
        batch_seqs=C.BATCH_SEQS,
        config_hash=sha256_bytes(canonical_json(C.as_dict())),
    )
    plan.plan_hash = plan.compute_hash()
    return plan
