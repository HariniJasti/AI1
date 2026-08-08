"""OPUS -- the data governance authority.

OPUS ("Observe, Prioritise, Utility-score, Schedule") is the only component
allowed to decide two things:

* **Which candidate data may enter the training mixture.**  Every candidate
  shard receives exactly one terminal decision -- ``accept``, ``reject`` or
  ``defer`` -- from a first-match rule cascade, and the decision is written to
  an append-only decision log with the rule that produced it.

* **Which lane weights the curriculum actually gets.**  A stage may request any
  weights it likes; OPUS refuses to compile a stage that would take a lane below
  its protected floor and overrides the request, recording the override.

Both paths are auditable after the fact:

* rejected and deferred candidates must never appear in any consumption record;
* accepted candidates must all appear in the admitted shard set;
* every stage whose request violates a floor must have a matching
  ``protected_floor_override`` record whose resolved weight equals the floor.

Quality scores are computed from the shard's actual tokens (type/token ratio,
duplicate 8-gram rate, document length regularity).  Nothing here is random and
nothing is hardcoded.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Sequence

import numpy as np

from . import config as C
from .manifest import ManifestError, ManifestIndex, ShardManifest
from .util.hashing import canonical_json, sha256_bytes

# thresholds, versioned together with the policy id in config.POLICY_VERSION
QUALITY_REJECT = 0.30       # below this a candidate is refused outright
QUALITY_DEFER = 0.45        # below this it is held for a later review round
CANDIDATE_BUDGET_FRAC = 0.25   # candidate tokens admitted, as a share of lane demand

DECISIONS = ("accept", "reject", "defer")


# --------------------------------------------------------------------------- #
# quality scoring
# --------------------------------------------------------------------------- #


def _dup_ngram_ratio(tokens: np.ndarray, n: int = 8) -> float:
    if tokens.size <= n:
        return 0.0
    win = np.lib.stride_tricks.sliding_window_view(tokens, n)
    step = max(1, win.shape[0] // 20000)          # bounded work on large shards
    win = win[::step]
    packed = [w.tobytes() for w in win]
    uniq = len(set(packed))
    return 1.0 - uniq / len(packed)


def score_shard(manifest: ShardManifest, tokens: np.ndarray) -> dict:
    """Deterministic utility score in [0, 1] computed from the shard's tokens."""
    total = int(tokens.size)
    uniq = int(np.unique(tokens).size)
    ttr = uniq / total if total else 0.0
    # a healthy shard of this size sits around 0.05-0.25 type/token ratio
    ttr_norm = float(np.clip(ttr / 0.20, 0.0, 1.0))

    dup = _dup_ngram_ratio(tokens)
    dup_score = float(np.clip(1.0 - dup / 0.25, 0.0, 1.0))

    lens = np.array([r.n_tokens for r in manifest.docs], dtype=np.float64)
    mean_len = float(lens.mean()) if lens.size else 0.0
    # reward documents that are long enough to be worth a sequence slot
    len_score = float(np.clip(mean_len / (0.5 * C.SEQ_LEN), 0.0, 1.0))

    score = 0.45 * ttr_norm + 0.35 * dup_score + 0.20 * len_score
    return {
        "score": round(float(score), 6),
        "type_token_ratio": round(ttr, 6),
        "dup_8gram_ratio": round(dup, 6),
        "mean_doc_tokens": round(mean_len, 3),
        "components": {"ttr_norm": round(ttr_norm, 6),
                       "dup_score": round(dup_score, 6),
                       "len_score": round(len_score, 6)},
    }


# --------------------------------------------------------------------------- #
# decision records
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class Decision:
    candidate_id: str
    lane: str
    split: str
    n_tokens: int
    n_docs: int
    decision: str
    rule: str
    rationale: str
    metrics: dict
    policy_version: str
    override: str | None = None
    prior_decision: str | None = None
    prior_rule: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class StageResolution:
    stage: str
    requested: dict
    resolved: dict
    floors: dict
    overrides: list[dict]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# stage weight review (protected floors)
# --------------------------------------------------------------------------- #


def resolve_stage_weights(stage: C.StageSpec) -> StageResolution:
    """Raise any lane below its protected floor and renormalise the remainder.

    Iterated to a fixed point: raising one lane shrinks the others, which can
    push a second lane under its own floor.
    """
    floors = {l.name: l.protected_floor for l in C.LANES}
    requested = dict(stage.raw_weights)
    total = sum(requested.values())
    weights = {k: v / total for k, v in requested.items()}

    pinned: dict[str, float] = {}
    overrides: list[dict] = []

    for _ in range(len(C.LANE_NAMES) + 1):
        violated = [k for k, v in weights.items() if k not in pinned and v < floors[k] - 1e-12]
        if not violated:
            break
        for k in sorted(violated):
            overrides.append({
                "lane": k,
                "requested_share": round(weights[k], 9),
                "protected_floor": floors[k],
                "resolved_share": floors[k],
                "reason": "requested share below protected floor",
            })
            pinned[k] = floors[k]
        free_mass = 1.0 - sum(pinned.values())
        if free_mass < 0:
            raise ValueError(f"stage {stage.name}: protected floors exceed 1.0")
        free_keys = [k for k in weights if k not in pinned]
        free_total = sum(weights[k] for k in free_keys) or 1.0
        new_w = dict(pinned)
        for k in free_keys:
            new_w[k] = weights[k] / free_total * free_mass
        weights = new_w

    resolved = {k: round(weights[k], 12) for k in sorted(weights)}
    s = sum(resolved.values())
    resolved = {k: v / s for k, v in resolved.items()}
    return StageResolution(stage.name, {k: requested[k] for k in sorted(requested)},
                           resolved, floors, overrides)


# --------------------------------------------------------------------------- #
# candidate review
# --------------------------------------------------------------------------- #


class Opus:
    def __init__(self, index: ManifestIndex, store, firewall, log=None):
        self.index = index
        self.store = store
        self.firewall = firewall
        self.log = log
        self.decisions: list[Decision] = []
        self.stage_resolutions: list[StageResolution] = []

    # -- demand model ------------------------------------------------------- #
    def lane_demand_tokens(self, weights_by_stage: dict[str, dict]) -> dict[str, int]:
        """Tokens each lane must supply over the whole run, under given weights."""
        demand = {l: 0.0 for l in C.LANE_NAMES}
        for stage in C.STAGES:
            w = weights_by_stage[stage.name]
            slots = stage.n_steps * C.SLOTS_PER_BATCH
            for lane in C.LANE_NAMES:
                demand[lane] += w[lane] * slots
        return {k: int(round(v)) for k, v in demand.items()}

    # -- the cascade --------------------------------------------------------- #
    def review_candidates(self, candidate_ids: Sequence[str], *,
                          requested_demand: dict[str, int],
                          floor_demand: dict[str, int]) -> list[Decision]:
        contaminated = self.firewall.scan_contamination(
            [self.index.by_id(c) for c in candidate_ids])

        scored: list[tuple[ShardManifest, dict]] = []
        for cid in sorted(candidate_ids):
            m = self.index.by_id(cid)
            try:
                m.validate(self.store.dir, deep=True)
                manifest_ok, manifest_err = True, ""
            except ManifestError as exc:
                manifest_ok, manifest_err = False, str(exc)
            metrics = score_shard(m, np.asarray(self.store.array(cid)))
            metrics["manifest_valid"] = manifest_ok
            metrics["manifest_error"] = manifest_err
            metrics["tokenizer_hash"] = m.tokenizer_hash
            metrics["contaminated_docs"] = [d["doc_id"] for d in contaminated.get(cid, [])]
            scored.append((m, metrics))

        budget = {lane: int(CANDIDATE_BUDGET_FRAC * requested_demand[lane])
                  for lane in C.LANE_NAMES}
        floor_req = {lane: int(CANDIDATE_BUDGET_FRAC * floor_demand[lane])
                     for lane in C.LANE_NAMES}
        admitted_tokens = {lane: 0 for lane in C.LANE_NAMES}

        # deterministic review order: best score first inside each lane
        order = sorted(scored, key=lambda t: (t[0].lane, -t[1]["score"], t[0].shard_id))

        for m, metrics in order:
            d = self._decide(m, metrics, admitted_tokens, budget)
            if d.decision == "accept":
                admitted_tokens[m.lane] += m.n_tokens
            self.decisions.append(d)

        # ---- protected-floor override pass -------------------------------- #
        for lane in C.LANE_NAMES:
            need = floor_req[lane]
            if admitted_tokens[lane] >= need:
                continue
            promotable = [d for d in self.decisions
                          if d.lane == lane and d.decision == "defer"]
            promotable.sort(key=lambda d: (-d.metrics["score"], d.candidate_id))
            for d in promotable:
                if admitted_tokens[lane] >= need:
                    break
                d.prior_decision, d.prior_rule = d.decision, d.rule
                d.decision = "accept"
                d.rule = "protected_floor_override"
                d.override = "protected_floor"
                d.rationale = (
                    f"lane '{lane}' had {admitted_tokens[lane]} admitted candidate tokens "
                    f"against a protected-floor requirement of {need}; promoting a candidate "
                    f"previously deferred by rule '{d.prior_rule}'")
                admitted_tokens[lane] += d.n_tokens
                if self.log:
                    self.log.pas("opus_protected_floor_override", candidate=d.candidate_id,
                                 lane=lane, prior=d.prior_rule,
                                 admitted_tokens=admitted_tokens[lane], required=need)

        if self.log:
            for d in sorted(self.decisions, key=lambda d: d.candidate_id):
                self.log.info("opus_decision", candidate=d.candidate_id, lane=d.lane,
                              decision=d.decision, rule=d.rule,
                              score=d.metrics["score"], tokens=d.n_tokens,
                              override=d.override or "-")
        return self.decisions

    def _decide(self, m: ShardManifest, metrics: dict,
                admitted: dict[str, int], budget: dict[str, int]) -> Decision:
        mk = lambda dec, rule, why: Decision(  # noqa: E731
            candidate_id=m.shard_id, lane=m.lane, split=m.split, n_tokens=m.n_tokens,
            n_docs=m.n_docs, decision=dec, rule=rule, rationale=why, metrics=metrics,
            policy_version=C.POLICY_VERSION)

        if m.split != "train":
            return mk("reject", "split_not_train",
                      f"candidate is labelled '{m.split}' and may never be trained on")
        if not metrics["manifest_valid"]:
            return mk("reject", "manifest_invalid", metrics["manifest_error"])
        if m.tokenizer_hash != self.index.tokenizer_hash:
            return mk("reject", "tokenizer_hash_mismatch",
                      f"built with tokenizer {m.tokenizer_hash[:12]}, frozen tokenizer is "
                      f"{self.index.tokenizer_hash[:12]}")
        if metrics["contaminated_docs"]:
            return mk("reject", "holdout_contamination",
                      f"{len(metrics['contaminated_docs'])} document(s) share a content hash "
                      f"with held-out data: {metrics['contaminated_docs'][:3]}")
        if metrics["score"] < QUALITY_REJECT:
            return mk("reject", "quality_below_floor",
                      f"utility {metrics['score']:.3f} < reject threshold {QUALITY_REJECT}")
        if metrics["score"] < QUALITY_DEFER:
            return mk("defer", "quality_marginal",
                      f"utility {metrics['score']:.3f} < accept threshold {QUALITY_DEFER}; "
                      f"held for a later review round")
        if admitted[m.lane] + m.n_tokens > budget[m.lane]:
            return mk("defer", "lane_budget_exhausted",
                      f"lane '{m.lane}' candidate budget is {budget[m.lane]} tokens; "
                      f"{admitted[m.lane]} already admitted, this shard adds {m.n_tokens}")
        return mk("accept", "meets_policy",
                  f"utility {metrics['score']:.3f} >= {QUALITY_DEFER} and lane budget permits")

    # -- outputs -------------------------------------------------------------- #
    def accepted_ids(self) -> list[str]:
        return sorted(d.candidate_id for d in self.decisions if d.decision == "accept")

    def refused_ids(self) -> list[str]:
        return sorted(d.candidate_id for d in self.decisions if d.decision != "accept")

    def write_decision_log(self, path: pathlib.Path) -> str:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for d in sorted(self.decisions, key=lambda d: d.candidate_id):
                fh.write(json.dumps(d.to_dict(), sort_keys=True) + "\n")
        return sha256_bytes(path.read_bytes())

    def write_stage_log(self, path: pathlib.Path) -> str:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = [r.to_dict() for r in self.stage_resolutions]
        path.write_text(json.dumps(blob, indent=1, sort_keys=True), encoding="utf-8")
        return sha256_bytes(canonical_json(blob))

    def summary(self) -> dict:
        out = {d: 0 for d in DECISIONS}
        for d in self.decisions:
            out[d.decision] += 1
        return {
            "n_candidates": len(self.decisions),
            "counts": out,
            "n_floor_overrides": sum(1 for d in self.decisions if d.override == "protected_floor"),
            "rules_fired": sorted({d.rule for d in self.decisions}),
            "policy_version": C.POLICY_VERSION,
        }
