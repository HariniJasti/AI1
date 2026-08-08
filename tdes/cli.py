"""Process-level entry points.

Each phase of the demonstration runs in its own process.  That is not
decoration: the crash has to be a real ``SIGKILL`` of a real process, and the
resume has to rebuild every object from artifacts on disk.  Running them in one
interpreter would let in-memory state do work that recovery is supposed to do.

Usage::

    python -m tdes.cli prepare
    python -m tdes.cli train  --run-id r1 --end 120 --crash-at 71
    python -m tdes.cli train  --run-id r2 --end 120 --resume
    python -m tdes.cli fork   --run-id r3 --branch exp-instruct --from-step 39 --steps 8
    python -m tdes.cli replay --from 24 --to 40
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from . import config as C
from .trainer import TrainArgs, train
from .util.eventlog import EventLog


def _log(run_id: str) -> EventLog:
    return EventLog(C.ARTIFACTS, run_id=run_id, echo=True)


def _emit_result(run_id: str, payload: dict) -> pathlib.Path:
    path = C.ARTIFACTS / f"segment_{run_id}.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tdes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--run-id", default="prepare")

    for name in ("train", "fork"):
        q = sub.add_parser(name)
        q.add_argument("--run-id", required=True)
        q.add_argument("--branch", default="main")
        q.add_argument("--end", type=int, default=C.TOTAL_STEPS)
        q.add_argument("--crash-at", type=int, default=None)
        q.add_argument("--resume", action="store_true")
        q.add_argument("--from-branch", default="main")
        q.add_argument("--from-step", type=int, default=C.FORK_FROM_STEP)
        q.add_argument("--steps", type=int, default=C.FORK_STEPS)

    r = sub.add_parser("replay")
    r.add_argument("--run-id", default="replay")
    r.add_argument("--branch", default="main")
    r.add_argument("--from", dest="start", type=int, default=C.REPLAY_FROM)
    r.add_argument("--to", dest="end", type=int, default=C.REPLAY_TO)

    a = sub.add_parser("audit")
    a.add_argument("--run-id", default="audit")

    args = ap.parse_args(argv)
    log = _log(args.run_id)

    if args.cmd == "prepare":
        from .prepare import prepare
        _emit_result(args.run_id, prepare(log))
        return 0

    if args.cmd == "train":
        res = train(TrainArgs(run_id=args.run_id, branch=args.branch, end_step=args.end,
                              resume=args.resume, crash_at=args.crash_at), log)
        _emit_result(args.run_id, res)
        return 0

    if args.cmd == "fork":
        res = train(TrainArgs(run_id=args.run_id, branch=args.branch,
                              end_step=args.from_step + 1 + args.steps,
                              fork_from_branch=args.from_branch,
                              fork_from_step=args.from_step), log)
        _emit_result(args.run_id, res)
        return 0

    if args.cmd == "replay":
        from .replay import replay_interval
        res = replay_interval(args.branch, args.start, args.end, log)
        _emit_result(args.run_id, res)
        return 0 if res["all_matched"] else 1

    if args.cmd == "audit":
        from .audit import run_audit
        res = run_audit(log)
        return 0 if res["overall"] == "PASS" else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
