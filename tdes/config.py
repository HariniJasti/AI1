"""Central configuration for the TDES-V5 demonstration.

Everything that influences the data stream lives here and is hashed into
``mixture_plan.json`` / ``run_config.json``, so a run can be reproduced from the
artifacts alone.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Literal

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
WORK = ROOT / "work"                      # intermediate, regenerable
ARTIFACTS = ROOT / "submission_artifacts"  # graded output

SHARD_DIR = WORK / "shards"
TOKENIZER_PATH = WORK / "tokenizer.json"

MANIFEST_DIR = ARTIFACTS / "manifests"
LEDGER_DIR = ARTIFACTS / "ledgers"
CKPT_DIR = ARTIFACTS / "checkpoints"

Split = Literal["train", "val", "eval"]
PackingPolicy = Literal["concat_split", "single_pad", "bin_pack"]

# --------------------------------------------------------------------------- #
# Lanes
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class LaneSpec:
    name: str
    packing_policy: PackingPolicy
    protected_floor: float          # minimum share of a batch, never violated
    description: str


LANES: tuple[LaneSpec, ...] = (
    LaneSpec("prose", "concat_split", 0.150,
             "Long-form natural language; concatenated then split at fixed length."),
    LaneSpec("code", "concat_split", 0.100,
             "Source files; concatenated then split, cross-file attention masked."),
    LaneSpec("docs", "bin_pack", 0.100,
             "Short technical sections; greedily bin-packed, whole units only."),
    LaneSpec("instruct", "single_pad", 0.050,
             "Prompt/response pairs; one per sequence, loss on the response only."),
)

LANE_NAMES: tuple[str, ...] = tuple(l.name for l in LANES)
LANE_BY_NAME = {l.name: l for l in LANES}

# --------------------------------------------------------------------------- #
# Curriculum
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class StageSpec:
    name: str
    start_step: int
    end_step: int                     # exclusive
    raw_weights: dict                 # lane -> requested share (sums to 1.0)
    note: str

    @property
    def n_steps(self) -> int:
        return self.end_step - self.start_step


# stage 2 deliberately requests prose=0.05, below its 0.15 protected floor, so
# the floor-enforcement path and the OPUS protected-floor override both fire.
STAGES: tuple[StageSpec, ...] = (
    StageSpec("foundation", 0, 40,
              {"prose": 0.50, "code": 0.20, "docs": 0.25, "instruct": 0.05},
              "Broad language coverage first."),
    StageSpec("technical", 40, 80,
              {"prose": 0.25, "code": 0.35, "docs": 0.25, "instruct": 0.15},
              "Shift weight toward code and reference material."),
    StageSpec("alignment", 80, 120,
              {"prose": 0.05, "code": 0.30, "docs": 0.20, "instruct": 0.45},
              "Instruction-heavy; requested prose share violates its floor."),
)

TOTAL_STEPS = STAGES[-1].end_step

# --------------------------------------------------------------------------- #
# Shapes and schedule
# --------------------------------------------------------------------------- #

MASTER_SEED = 20260807

SEQ_LEN = 256              # tokens per sequence
BATCH_SEQS = 8             # sequences per batch
SLOTS_PER_BATCH = SEQ_LEN * BATCH_SEQS
APPORTION_PERIOD = 80      # sequence slots per apportionment period (10 batches);
#                            divides every stage exactly, so realised lane shares
#                            equal planned shares with zero residual

VOCAB_SIZE = 4096
D_MODEL = 128
N_LAYER = 4
N_HEAD = 4
DROPOUT = 0.0              # zero: determinism of the loss trace is easier to audit
LEARNING_RATE = 3e-4
WARMUP_STEPS = 20
GRAD_CLIP = 1.0

CHECKPOINT_EVERY = 20      # steps
CRASH_AT_STEP = 71         # hard SIGKILL inside this step, after some records land
REPLAY_FROM, REPLAY_TO = 24, 40    # closed-open interval replayed and re-hashed
FORK_FROM_STEP = 39        # branch parent checkpoint (a checkpointed step)
FORK_STEPS = 8             # steps executed on the branch

# --------------------------------------------------------------------------- #
# Corpus split policy
# --------------------------------------------------------------------------- #

VAL_FRACTION = 0.06
EVAL_FRACTION = 0.06

# Number of eval documents deliberately copied into the *candidate* pool to
# prove that the contamination scan and the OPUS reject path actually fire.
PLANTED_CONTAMINANTS = 3

# --------------------------------------------------------------------------- #

POLICY_VERSION = "opus-policy-1.3.0"
SCHEMA_VERSION = "tdes-evidence-1.0"


def as_dict() -> dict:
    """The hashable description of this configuration."""
    return {
        "master_seed": MASTER_SEED,
        "seq_len": SEQ_LEN,
        "batch_seqs": BATCH_SEQS,
        "apportion_period": APPORTION_PERIOD,
        "vocab_size": VOCAB_SIZE,
        "d_model": D_MODEL,
        "n_layer": N_LAYER,
        "n_head": N_HEAD,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "warmup_steps": WARMUP_STEPS,
        "grad_clip": GRAD_CLIP,
        "total_steps": TOTAL_STEPS,
        "checkpoint_every": CHECKPOINT_EVERY,
        "lanes": [dataclasses.asdict(l) for l in LANES],
        "stages": [dataclasses.asdict(s) for s in STAGES],
        "val_fraction": VAL_FRACTION,
        "eval_fraction": EVAL_FRACTION,
        "policy_version": POLICY_VERSION,
    }
