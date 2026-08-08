"""Checkpoints bound to ledger offsets.

A checkpoint is two files:

``<name>.pt``    model weights, optimiser state and RNG state
``<name>.json``  a hashed sidecar that pins the checkpoint to the data system

The sidecar is what makes recovery provable.  It records:

* the **ledger offsets** -- record count *and* chain head for both ledgers, so a
  resumed run can tell durable history from work lost in the crash;
* the **expected next batch** -- id, plan hash and materialised content hash of
  step ``N+1``, computed at save time.  After resume the first batch produced
  must match all three, which is exactly the "no skipped or repeated batch"
  property;
* the identity of everything upstream: tokenizer hash, manifest index hash,
  mixture plan hash, config hash;
* a hash of the model and optimiser state, so "resumed from the same weights"
  is verifiable rather than assumed.
"""

from __future__ import annotations

import dataclasses
import io
import json
import pathlib
from typing import Any

import torch

from .util.hashing import canonical_json, sha256_bytes, sha256_file

CKPT_SCHEMA = "tdes-checkpoint-1"


def state_hash(state: dict[str, Any]) -> str:
    """Order-independent-by-key hash of a tensor state dict."""
    parts = []
    for k in sorted(state):
        v = state[k]
        if torch.is_tensor(v):
            parts.append(f"{k}:{tuple(v.shape)}:{v.dtype}".encode())
            parts.append(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            parts.append(f"{k}:{v!r}".encode())
    return sha256_bytes(b"|".join(parts))


def optim_state_hash(opt: torch.optim.Optimizer) -> str:
    buf = io.BytesIO()
    torch.save(opt.state_dict(), buf)
    return sha256_bytes(buf.getvalue())


@dataclasses.dataclass
class CheckpointMeta:
    schema: str
    name: str
    run_id: str
    branch: str
    parent_run_id: str | None
    fork_from_step: int | None
    step: int                       # last completed step
    next_step: int
    stage: str
    tokens_seen: int
    loss_tokens_seen: int
    ledger_offsets: dict
    expected_next_batch: dict
    tokenizer_hash: str
    manifest_index_hash: str
    mixture_plan_hash: str
    config_hash: str
    model_state_hash: str
    optim_state_hash: str
    pt_file: str
    pt_sha256: str
    meta_hash: str = ""

    def body(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("meta_hash")
        return d

    def compute_hash(self) -> str:
        return sha256_bytes(canonical_json(self.body()))

    def to_dict(self) -> dict:
        d = self.body()
        d["meta_hash"] = self.meta_hash or self.compute_hash()
        return d

    @staticmethod
    def read(path: pathlib.Path) -> "CheckpointMeta":
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        meta = CheckpointMeta(**d)
        if meta.meta_hash and meta.meta_hash != meta.compute_hash():
            raise ValueError(f"checkpoint sidecar {path} was modified")
        return meta


def save_checkpoint(ckpt_dir: pathlib.Path, *, name: str, model, optimizer,
                    meta_fields: dict) -> CheckpointMeta:
    ckpt_dir = pathlib.Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_path = ckpt_dir / f"{name}.pt"

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }
    torch.save(payload, pt_path)

    meta = CheckpointMeta(
        schema=CKPT_SCHEMA,
        name=name,
        model_state_hash=state_hash(model.state_dict()),
        optim_state_hash=optim_state_hash(optimizer),
        pt_file=pt_path.name,
        pt_sha256=sha256_file(pt_path),
        **meta_fields,
    )
    meta.meta_hash = meta.compute_hash()
    (ckpt_dir / f"{name}.json").write_text(
        json.dumps(meta.to_dict(), indent=1, sort_keys=True), encoding="utf-8")
    return meta


def load_checkpoint(ckpt_dir: pathlib.Path, name: str, model, optimizer
                    ) -> tuple[CheckpointMeta, dict]:
    ckpt_dir = pathlib.Path(ckpt_dir)
    meta = CheckpointMeta.read(ckpt_dir / f"{name}.json")
    pt_path = ckpt_dir / meta.pt_file
    digest = sha256_file(pt_path)
    if digest != meta.pt_sha256:
        raise ValueError(f"checkpoint payload {pt_path} does not match its sidecar hash")

    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng_state"])

    restored = state_hash(model.state_dict())
    if restored != meta.model_state_hash:
        raise ValueError("model weights after load differ from the checkpointed state")
    return meta, {"model_state_hash": restored, "pt_sha256": digest,
                  "meta_hash": meta.meta_hash}


def latest_checkpoint(ckpt_dir: pathlib.Path, branch: str) -> CheckpointMeta | None:
    ckpt_dir = pathlib.Path(ckpt_dir)
    if not ckpt_dir.exists():
        return None
    metas = []
    for p in sorted(ckpt_dir.glob("*.json")):
        try:
            m = CheckpointMeta.read(p)
        except Exception:
            continue
        if m.branch == branch:
            metas.append(m)
    if not metas:
        return None
    return max(metas, key=lambda m: m.step)


def checkpoint_name(branch: str, step: int) -> str:
    return f"ckpt_{branch}_step{step:06d}"
