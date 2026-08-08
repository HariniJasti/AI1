"""Loading the prepared data system in a fresh process.

Every process that touches data -- the initial run, the resumed run, the fork,
the replayer, the auditor -- reconstructs the system the same way, from
artifacts on disk, with full validation.  There is no in-memory state carried
across a crash, which is precisely the point.
"""

from __future__ import annotations

import dataclasses
import json

from . import config as C
from .firewall import Firewall
from .manifest import ManifestIndex
from .mixture import MixturePlan
from .sampler import Sampler
from .shards import ShardStore
from .tokenizer import Tokenizer


@dataclasses.dataclass
class System:
    index: ManifestIndex
    store: ShardStore
    plan: MixturePlan
    firewall: Firewall
    admitted: set[str]
    tokenizer_hash: str
    config_hash: str

    def sampler(self, branch: str = "main") -> Sampler:
        return Sampler(self.plan, branch=branch)

    def identity(self) -> dict:
        return {
            "tokenizer_hash": self.tokenizer_hash,
            "manifest_index_hash": self.index.index_hash or self.index.compute_hash(),
            "mixture_plan_hash": self.plan.plan_hash or self.plan.compute_hash(),
            "config_hash": self.config_hash,
        }


def load_system(log=None, *, deep: bool = False) -> System:
    index = ManifestIndex.load(C.MANIFEST_DIR)
    tok = Tokenizer.load(C.TOKENIZER_PATH, expect_hash=index.tokenizer_hash)
    store = ShardStore(index, C.SHARD_DIR, deep=deep)
    plan = MixturePlan.read(C.MANIFEST_DIR, index)
    admitted = {sid for ids in plan.admitted_shards.values() for sid in ids}
    fw = Firewall(index, log=log)

    holdout = index.holdout_shard_ids() & admitted
    if holdout:
        raise RuntimeError(f"admitted set contains held-out shards: {sorted(holdout)}")
    stale = {s.shard_id for s in index.shards
             if s.tokenizer_hash != index.tokenizer_hash} & admitted
    if stale:
        raise RuntimeError(f"admitted set contains shards built with a superseded "
                           f"tokenizer: {sorted(stale)}")

    cfg = json.loads((C.ARTIFACTS / "run_config.json").read_text(encoding="utf-8"))
    if log is not None:
        log.pas("system_loaded", shards=len(index.shards), admitted=len(admitted),
                tokenizer=tok.content_hash[:12], mixture=plan.plan_hash[:12],
                deep_validated=deep)
    return System(index, store, plan, fw, admitted, tok.content_hash, cfg["config_hash"])
