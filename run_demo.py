#!/usr/bin/env python3
"""One command that runs the entire TDES-V5 demonstration.

    python run_demo.py

Phases, each in its own process so that nothing survives in memory that
recovery is supposed to reconstruct from disk:

    1  prepare   shards, manifests, firewall, OPUS, mixture, packing plans
    2  train     steps 0..119, deliberately SIGKILLed inside step 71
    3  resume    reload the last checkpoint, roll the ledgers back, continue
    4  replay    reconstruct a historical interval and compare hashes
    5  fork      branch from an earlier checkpoint onto a new lineage
    6  measure   throughput and packing efficiency, recomputed from the ledgers
    7  audit     recompute every claim and emit the evidence bundle

Exit code 0 means the audit passed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tdes import config as C                                    # noqa: E402
from tdes.util.eventlog import EventLog                          # noqa: E402

PY = sys.executable
FORK_BRANCH = "exp-instruct"


def sh(args: list[str], *, expect_signal: int | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run([PY, "-m", "tdes.cli", *args], cwd=ROOT)
    if expect_signal is not None:
        if proc.returncode != -expect_signal:
            raise SystemExit(
                f"expected the process to die from signal {expect_signal}, "
                f"got return code {proc.returncode}")
        return proc
    if proc.returncode != 0:
        raise SystemExit(f"phase failed: {' '.join(args)} (exit {proc.returncode})")
    return proc


def clean() -> None:
    for p in (C.ARTIFACTS, C.WORK):
        if p.exists():
            for f in p.rglob("*.bin"):
                f.chmod(0o644)
            shutil.rmtree(p)
    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    C.WORK.mkdir(parents=True, exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true",
                    help="do not wipe previous artifacts before running")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.keep:
        clean()

    log = EventLog(C.ARTIFACTS, run_id="demo", echo=True)
    log.banner("TDES-V5  Training Data Execution System  --  full demonstration")
    log.info("demo_started", python=sys.version.split()[0], root=str(ROOT),
             total_steps=C.TOTAL_STEPS, crash_at=C.CRASH_AT_STEP,
             replay=f"[{C.REPLAY_FROM},{C.REPLAY_TO})", fork_from=C.FORK_FROM_STEP)

    # 1 ---------------------------------------------------------------- prepare
    sh(["prepare", "--run-id", "prepare"])

    # 2 ------------------------------------------------------- train until crash
    log.banner("PHASE 2  train  (this process will be SIGKILLed inside step "
               f"{C.CRASH_AT_STEP})")
    sh(["train", "--run-id", "run-a", "--branch", "main", "--end", str(C.TOTAL_STEPS),
        "--crash-at", str(C.CRASH_AT_STEP)], expect_signal=9)
    marker = json.loads((C.ARTIFACTS / "crash_marker.json").read_text())
    log.pas("crash_confirmed", killed_by="SIGKILL", step=marker["step"],
            consumption_records_at_crash=marker["consumption_records_at_crash"],
            learning_records_at_crash=marker["learning_records_at_crash"])

    # 3 -------------------------------------------------------------- resume
    log.banner("PHASE 3  resume from the last checkpoint")
    sh(["train", "--run-id", "run-b", "--branch", "main", "--end", str(C.TOTAL_STEPS),
        "--resume"])

    # 4 -------------------------------------------------------------- replay
    sh(["replay", "--run-id", "replay", "--branch", "main",
        "--from", str(C.REPLAY_FROM), "--to", str(C.REPLAY_TO)])

    # 5 ---------------------------------------------------------------- fork
    log.banner(f"PHASE 5  fork branch {FORK_BRANCH!r} from checkpoint step "
               f"{C.FORK_FROM_STEP}")
    sh(["fork", "--run-id", "run-c", "--branch", FORK_BRANCH,
        "--from-branch", "main", "--from-step", str(C.FORK_FROM_STEP),
        "--steps", str(C.FORK_STEPS)])

    from tdes.replay import compare_branches
    fork_report = compare_branches("main", FORK_BRANCH, C.FORK_FROM_STEP, log)
    (C.ARTIFACTS / "fork_report.json").write_text(
        json.dumps(fork_report, indent=1, sort_keys=True), encoding="utf-8")
    if not fork_report["diverges_after_fork"]:
        log.fail("branch_diverged", report=fork_report)
        raise SystemExit("the fork did not diverge from its parent")
    log.pas("branch_diverged", parent="main", branch=FORK_BRANCH,
            fork_step=C.FORK_FROM_STEP,
            divergent_steps=len(fork_report["divergent_batches"]),
            example=fork_report["example"])

    # 6 ---------------------------------------------------------- performance
    log.banner("PHASE 6  measure throughput and packing efficiency")
    from tdes.perf import build_performance_report
    build_performance_report(["main", FORK_BRANCH], log)

    # 7 --------------------------------------------------------------- audit
    from tdes.audit import run_audit
    bundle = run_audit(log)

    wall = time.perf_counter() - t0
    log.banner("RESULT")
    log.info("demo_finished", wall_time_s=round(wall, 2), overall=bundle["overall"],
             checks=bundle["summary"]["checks"], passed=bundle["summary"]["passed"],
             failed=bundle["summary"]["failed"])

    print()
    print(f"  overall      : {bundle['overall']}")
    print(f"  checks       : {bundle['summary']['passed']}/{bundle['summary']['checks']} passed")
    print(f"  wall time    : {wall:.1f}s")
    print(f"  artifacts    : {C.ARTIFACTS}")
    print(f"  evidence     : {C.ARTIFACTS / 'evidence.md'}")
    for c in bundle["checks"]:
        print(f"    [{c['result']}] {c['requirement']}")
    print()
    return 0 if bundle["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
