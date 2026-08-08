"""Raw files -> normalised document records.

A *document* is the atomic unit the rest of the system reasons about.  Each one
carries a stable id, a lane, a split (train / val / eval), a content hash and,
for instruction data, an explicit prompt/response boundary that the packer turns
into a loss mask.

Split assignment is deterministic: it is a function of the document id, so the
same document always lands in the same split no matter how the corpus is
re-scanned.  Nothing about the split depends on iteration order.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Iterator

from . import config as C
from .util.hashing import sha256_bytes
from .util.rng import derive_unit


@dataclasses.dataclass(frozen=True)
class Document:
    doc_id: str
    lane: str
    split: str
    source: str
    text: str
    content_sha256: str
    prompt_chars: int = 0     # >0 for instruct: prefix that must be loss-masked
    provenance: str = "original"

    @property
    def n_chars(self) -> int:
        return len(self.text)


def _mk(doc_id: str, lane: str, source: str, text: str,
        prompt_chars: int = 0, provenance: str = "original",
        force_split: str | None = None) -> Document:
    content_hash = sha256_bytes(text.encode("utf-8"))
    split = force_split or _assign_split(doc_id)
    return Document(doc_id, lane, split, source, text, content_hash, prompt_chars, provenance)


def _assign_split(doc_id: str) -> str:
    u = derive_unit(C.MASTER_SEED, "split", doc_id)
    if u < C.EVAL_FRACTION:
        return "eval"
    if u < C.EVAL_FRACTION + C.VAL_FRACTION:
        return "val"
    return "train"


# --------------------------------------------------------------------------- #
# lane builders
# --------------------------------------------------------------------------- #

_SCENE = re.compile(r"\n\n+")


def _prose_docs() -> Iterator[Document]:
    path = C.DATA_RAW / "prose_tinyshakespeare.txt"
    text = path.read_text(encoding="utf-8")
    chunks, buf = [], []
    size = 0
    for para in _SCENE.split(text):
        para = para.strip()
        if not para:
            continue
        buf.append(para)
        size += len(para)
        if size >= 3000:                     # ~3 KB documents
            chunks.append("\n\n".join(buf))
            buf, size = [], 0
    if buf:
        chunks.append("\n\n".join(buf))
    for i, ch in enumerate(chunks):
        yield _mk(f"prose-{i:04d}", "prose", "tinyshakespeare", ch)


def _code_docs() -> Iterator[Document]:
    """Split each module at top-level ``def``/``class`` boundaries."""
    boundary = re.compile(r"^(?=(?:def |class |@))", re.M)
    for path in sorted((C.DATA_RAW / "code").glob("*.py")):
        src = path.read_text(encoding="utf-8")
        parts = [p for p in boundary.split(src) if p.strip()]
        merged, buf = [], ""
        for p in parts:
            buf += p
            if len(buf) >= 2500:
                merged.append(buf)
                buf = ""
        if buf.strip():
            merged.append(buf)
        for i, seg in enumerate(merged):
            yield _mk(f"code-{path.stem}-{i:03d}", "code", f"cpython/Lib/{path.name}", seg)


def _docs_docs() -> Iterator[Document]:
    """reStructuredText tutorial passages.

    Kept deliberately short (<= ~300 characters, roughly a third of a sequence)
    so that the ``bin_pack`` policy has to fit several whole units per sequence.
    """
    section = re.compile(r"\n(?=[=\-~^]{4,}\n)")
    for path in sorted((C.DATA_RAW / "docs").glob("*.rst")):
        src = path.read_text(encoding="utf-8")
        n = 0
        for seg in section.split(src):
            seg = seg.strip()
            if not seg:
                continue
            buf = []
            size = 0
            for para in _SCENE.split(seg):
                para = para.strip()
                if not para:
                    continue
                buf.append(para)
                size += len(para)
                if size >= 220:
                    unit = "\n\n".join(buf)[:300]
                    if len(unit) >= 80:
                        yield _mk(f"docs-{path.stem}-{n:03d}", "docs",
                                  f"cpython/Doc/tutorial/{path.name}", unit)
                        n += 1
                    buf, size = [], 0
            if buf:
                unit = "\n\n".join(buf)[:300]
                if len(unit) >= 80:
                    yield _mk(f"docs-{path.stem}-{n:03d}", "docs",
                              f"cpython/Doc/tutorial/{path.name}", unit)
                    n += 1


def _instruct_docs() -> Iterator[Document]:
    blob = json.loads((C.DATA_RAW / "instruct_alpaca_2k.json").read_text(encoding="utf-8"))
    for i, row in enumerate(blob):
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not instr or not out:
            continue
        prompt = f"### Instruction:\n{instr}\n"
        if inp:
            prompt += f"\n### Input:\n{inp}\n"
        prompt += "\n### Response:\n"
        text = prompt + out
        yield _mk(f"instruct-{i:05d}", "instruct", "stanford_alpaca", text,
                  prompt_chars=len(prompt))


# --------------------------------------------------------------------------- #


def build_corpus() -> list[Document]:
    """Scan the vendored corpus and return documents in a stable order."""
    docs: list[Document] = []
    docs += list(_prose_docs())
    docs += list(_code_docs())
    docs += list(_docs_docs())
    docs += list(_instruct_docs())
    docs.sort(key=lambda d: d.doc_id)
    return docs


def planted_contaminants(docs: list[Document]) -> list[Document]:
    """Verbatim copies of held-out eval documents, relabelled as train candidates.

    These exist so the contamination scan and the OPUS reject path are exercised
    by real inputs rather than asserted.  Each one keeps the *content* hash of
    the eval document it copies, which is exactly what the scan matches on.
    """
    evals = [d for d in docs if d.split == "eval"]
    evals.sort(key=lambda d: d.doc_id)
    out = []
    for i, src in enumerate(evals[: C.PLANTED_CONTAMINANTS]):
        out.append(
            Document(
                doc_id=f"candidate-contaminated-{i:02d}",
                lane=src.lane,
                split="train",                       # claims to be trainable
                source=f"planted-copy-of:{src.doc_id}",
                text=src.text,
                content_sha256=src.content_sha256,   # identical content hash
                prompt_chars=src.prompt_chars,
                provenance=f"copy_of:{src.doc_id}",
            )
        )
    return out


def corpus_stats(docs: list[Document]) -> dict:
    stats: dict = {"n_docs": len(docs), "n_chars": sum(d.n_chars for d in docs), "by_lane": {}}
    for lane in C.LANE_NAMES:
        sub = [d for d in docs if d.lane == lane]
        stats["by_lane"][lane] = {
            "n_docs": len(sub),
            "n_chars": sum(d.n_chars for d in sub),
            "splits": {
                s: sum(1 for d in sub if d.split == s) for s in ("train", "val", "eval")
            },
        }
    return stats
