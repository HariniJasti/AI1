#!/usr/bin/env python3
"""Run the whole demonstration twice from scratch and diff the results.

The claim being tested is stronger than "the audit passes": two independent
clean runs, in different processes, must produce the *same tokenizer, the same
manifests, the same mixture plan and the same 120 batches, byte for byte*.

    python scripts/verify_reproducibility.py

Takes roughly two minutes.  Exit code 0 means the two runs were identical.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tdes import config as C                                    # noqa: E402

KEYS = ("config_hash", "tokenizer_hash", "manifest_index_hash",
        "mixture_plan_hash", "stream_fingerprint")


def one_run(label: str) -> dict:
    print(f"\n=== {label}: python run_demo.py", flush=True)
    proc = subprocess.run([sys.executable, "run_demo.py"], cwd=ROOT,
                          stdout=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise SystemExit(f"{label}: the demo exited {proc.returncode}")
    bundle = json.loads((C.ARTIFACTS / "evidence.json").read_text())
    if bundle["overall"] != "PASS":
        raise SystemExit(f"{label}: the audit did not pass")
    ident = dict(bundle["identity"])
    ident["opus_decisions_sha256"] = _sha(C.LEDGER_DIR / "opus_decisions.jsonl")
    return ident


def _sha(path: pathlib.Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    a = one_run("run 1")
    b = one_run("run 2")

    print("\n" + "=" * 78)
    ok = True
    for key in list(KEYS) + ["opus_decisions_sha256"]:
        same = a.get(key) == b.get(key)
        ok &= same
        print(f"  {'MATCH ' if same else 'DIFFER'}  {key:24s} {str(a.get(key))[:32]}")
    print("=" * 78)
    print("\nreproducible across independent clean runs:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
