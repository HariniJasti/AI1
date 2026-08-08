"""Structured execution logging.

Every notable event is written twice:

* ``submission_artifacts/run.log``   -- human readable, one line per event
* ``submission_artifacts/events.jsonl`` -- machine readable, one JSON object
  per event, which the auditor parses.

Both files are opened in append mode and flushed + fsynced on every write, so a
hard crash (SIGKILL) cannot lose events that were logged before it.

Line format::

    2026-08-07T03:41:12.184Z [PASS] resume_next_batch_matched | step=48 batch_id=b000048
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import pathlib
from typing import Any


class EventLog:
    LEVELS = ("INFO", "PASS", "FAIL", "WARN", "STEP")

    def __init__(self, artifacts_dir: pathlib.Path, run_id: str, echo: bool = True):
        self.dir = pathlib.Path(artifacts_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_log = self.dir / "run.log"
        self.events = self.dir / "events.jsonl"
        self.run_id = run_id
        self.echo = echo
        self._seq = self._existing_seq()

    def _existing_seq(self) -> int:
        if not self.events.exists():
            return 0
        with open(self.events, "r", encoding="utf-8") as fh:
            return sum(1 for _ in fh)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _now() -> str:
        return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def emit(self, level: str, event: str, **fields: Any) -> dict:
        if level not in self.LEVELS:
            raise ValueError(f"unknown log level {level!r}")
        rec = {
            "seq": self._seq,
            "ts": self._now(),
            "run_id": self.run_id,
            "level": level,
            "event": event,
            "fields": fields,
        }
        self._seq += 1

        kv = " ".join(f"{k}={_fmt(v)}" for k, v in fields.items())
        line = f"{rec['ts']} [{level}] {event}" + (f" | {kv}" if kv else "")

        for path, payload in ((self.run_log, line + "\n"),
                              (self.events, json.dumps(rec, sort_keys=True) + "\n")):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        if self.echo:
            print(line, flush=True)
        return rec

    # convenience wrappers -------------------------------------------- #
    def info(self, event: str, **f: Any) -> dict:
        return self.emit("INFO", event, **f)

    def step(self, event: str, **f: Any) -> dict:
        return self.emit("STEP", event, **f)

    def warn(self, event: str, **f: Any) -> dict:
        return self.emit("WARN", event, **f)

    def pas(self, event: str, **f: Any) -> dict:
        """A verified invariant.  Rendered as ``[PASS] <event>``."""
        return self.emit("PASS", event, **f)

    def fail(self, event: str, **f: Any) -> dict:
        return self.emit("FAIL", event, **f)

    def banner(self, text: str) -> None:
        bar = "=" * 78
        with open(self.run_log, "a", encoding="utf-8") as fh:
            fh.write(f"\n{bar}\n== {text}\n{bar}\n")
            fh.flush()
            os.fsync(fh.fileno())
        if self.echo:
            print(f"\n{bar}\n== {text}\n{bar}", flush=True)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True, separators=(",", ":"))
    return str(v)


def read_events(artifacts_dir: pathlib.Path) -> list[dict]:
    path = pathlib.Path(artifacts_dir) / "events.jsonl"
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
