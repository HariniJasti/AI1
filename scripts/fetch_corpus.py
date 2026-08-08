"""Fetch the small public corpus used by the TDES-V5 demonstration.

The downloaded files are *vendored* into ``data/raw/`` and committed to the
repository, so ``run_demo.py`` never needs the network.  This script only has
to be re-run if you want to refresh the vendored copies.

Sources (all public):
  prose    - tinyshakespeare (public domain), karpathy/char-rnn
  code     - CPython standard library modules (PSF licence)
  docs     - CPython tutorial reStructuredText (PSF licence)
  instruct - Stanford Alpaca instruction data (CC BY-NC 4.0), truncated
"""

from __future__ import annotations

import json
import pathlib
import sys
import urllib.request

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"

GH = "https://raw.githubusercontent.com"

CODE_FILES = [
    "statistics.py",
    "dataclasses.py",
    "textwrap.py",
    "fractions.py",
    "csv.py",
    "heapq.py",
    "bisect.py",
    "queue.py",
    "graphlib.py",
    "shlex.py",
]

DOC_FILES = [
    "introduction.rst",
    "controlflow.rst",
    "datastructures.rst",
    "modules.rst",
    "classes.rst",
    "errors.rst",
    "inputoutput.rst",
    "stdlib.rst",
]

ALPACA_KEEP = 2000


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tdes-v5-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "code").mkdir(exist_ok=True)
    (RAW / "docs").mkdir(exist_ok=True)

    tgt = RAW / "prose_tinyshakespeare.txt"
    if not tgt.exists():
        print("prose  ->", tgt.name)
        tgt.write_bytes(get(f"{GH}/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"))

    for name in CODE_FILES:
        tgt = RAW / "code" / name
        if not tgt.exists():
            print("code   ->", name)
            tgt.write_bytes(get(f"{GH}/python/cpython/3.12/Lib/{name}"))

    for name in DOC_FILES:
        tgt = RAW / "docs" / name
        if not tgt.exists():
            print("docs   ->", name)
            tgt.write_bytes(get(f"{GH}/python/cpython/3.12/Doc/tutorial/{name}"))

    tgt = RAW / "instruct_alpaca_2k.json"
    if not tgt.exists():
        print("instruct -> alpaca (truncated to %d)" % ALPACA_KEEP)
        blob = json.loads(get(f"{GH}/tatsu-lab/stanford_alpaca/main/alpaca_data.json"))
        tgt.write_text(json.dumps(blob[:ALPACA_KEEP], ensure_ascii=False, indent=0))

    total = sum(p.stat().st_size for p in RAW.rglob("*") if p.is_file())
    print(f"vendored corpus: {total/1e6:.2f} MB in {RAW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
