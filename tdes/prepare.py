"""Phase 1: build every immutable artifact the training run depends on.

Order matters, and the order is the argument:

1. scan the corpus and assign splits (deterministically, by document id);
2. train and freeze the tokenizer **on the train split only**;
3. tokenise into sealed shards and write manifests;
4. validate every manifest and every shard byte;
5. run the evaluation firewall, including a deliberate attempt to admit
   held-out data and a content-level contamination scan;
6. let OPUS resolve the curriculum's lane weights against the protected floors,
   and review every candidate shard;
7. compile the mixture schedule and the per-lane packing plans.

Nothing downstream is allowed to look at raw text again: from here on the only
inputs are sealed shards and hashed manifests.
"""

from __future__ import annotations

import json
import pathlib

from . import config as C
from .corpus import build_corpus, planted_contaminants
from .firewall import Firewall
from .manifest import ManifestIndex
from .mixture import compile_mixture
from .opus import Opus, resolve_stage_weights
from .shards import ShardStore, assert_sealed, build_shards
from .tokenizer import Tokenizer, train_bpe
from .util.hashing import canonical_json, sha256_bytes

STALE_VOCAB = 1024          # the superseded tokenizer used for the rejected candidate


def prepare(log) -> dict:
    log.banner("PHASE 1  build shards, manifests, firewall, OPUS, mixture")

    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    C.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    C.LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    C.WORK.mkdir(parents=True, exist_ok=True)

    cfg = C.as_dict()
    config_hash = sha256_bytes(canonical_json(cfg))
    (C.ARTIFACTS / "run_config.json").write_text(
        json.dumps({"config": cfg, "config_hash": config_hash}, indent=1, sort_keys=True),
        encoding="utf-8")
    log.info("config_frozen", config_hash=config_hash[:12], total_steps=C.TOTAL_STEPS,
             seq_len=C.SEQ_LEN, batch_seqs=C.BATCH_SEQS)

    # -- 1. corpus ---------------------------------------------------------- #
    docs = build_corpus()
    contaminants = planted_contaminants(docs)
    train_docs = [d for d in docs if d.split == "train"]
    log.info("corpus_scanned", documents=len(docs), train=len(train_docs),
             val=sum(1 for d in docs if d.split == "val"),
             eval=sum(1 for d in docs if d.split == "eval"),
             planted_contaminants=len(contaminants))

    # -- 2. tokenizer ------------------------------------------------------- #
    train_manifest = {
        "n_docs": len(train_docs),
        "n_chars": sum(d.n_chars for d in train_docs),
        "splits_used": ["train"],
        "doc_set_hash": sha256_bytes(canonical_json(sorted(d.doc_id for d in train_docs))),
        "holdout_excluded": True,
    }
    tok = train_bpe([d.text for d in train_docs], C.VOCAB_SIZE, train_manifest)
    tok_hash = tok.save(C.TOKENIZER_PATH)
    log.pas("tokenizer_frozen", vocab=tok.vocab_size, merges=len(tok.merges),
            hash=tok_hash[:16], trained_on="train-split-only",
            doc_set_hash=train_manifest["doc_set_hash"][:12])

    reloaded = Tokenizer.load(C.TOKENIZER_PATH, expect_hash=tok_hash)
    log.pas("tokenizer_hash_verified", hash=reloaded.content_hash[:16],
            matches=reloaded.content_hash == tok_hash)

    # a superseded tokenizer, used to build one candidate shard that must be refused
    stale_pool = [d for d in train_docs if d.lane == "code"][:40]
    stale_tok = train_bpe([d.text for d in stale_pool], STALE_VOCAB,
                          {"n_docs": len(stale_pool), "note": "superseded tokenizer"})
    stale_docs = [d for d in train_docs if d.lane == "code"][:6]

    # -- 3. shards ---------------------------------------------------------- #
    index, candidate_ids = build_shards(
        docs, tok, stale_tok=stale_tok, stale_docs=stale_docs,
        contaminants=contaminants, shard_dir=C.SHARD_DIR, log=log)
    index.write(C.MANIFEST_DIR)
    for m in index.shards:
        m.write(C.MANIFEST_DIR)
    index.write(C.MANIFEST_DIR)          # rewrite so the index hash covers final manifests
    log.info("shards_created", n_shards=len(index.shards),
             n_tokens=sum(s.n_tokens for s in index.shards),
             candidates=len(candidate_ids), index_hash=index.index_hash[:12])

    unsealed = assert_sealed(C.SHARD_DIR)
    if unsealed:
        log.fail("shards_sealed", unsealed=unsealed)
        raise RuntimeError(f"shards not sealed: {unsealed}")
    log.pas("shards_sealed", n_shards=len(index.shards), mode="0444")

    # -- 4. manifest validation --------------------------------------------- #
    reloaded_index = ManifestIndex.load(C.MANIFEST_DIR)
    store = ShardStore(reloaded_index, C.SHARD_DIR, deep=True)
    log.pas("manifests_validated", **store.report)

    # -- 5. firewall --------------------------------------------------------- #
    fw = Firewall(reloaded_index, log=log)
    structural = fw.probe_structural()
    if structural["survivors"]:
        log.fail("eval_firewall_structural", survivors=structural["survivors"])
        raise RuntimeError("held-out shards survived the structural firewall")
    log.pas("eval_firewall_structural", attempted=structural["attempted"],
            blocked=structural["blocked"], survivors=0)

    train_shards = fw.admissible_shards(reloaded_index.shards)
    base_ids = [s.shard_id for s in train_shards if s.shard_id not in set(candidate_ids)]

    # -- 6. OPUS -------------------------------------------------------------- #
    resolutions = [resolve_stage_weights(s) for s in C.STAGES]
    opus = Opus(reloaded_index, store, fw, log=log)
    opus.stage_resolutions = resolutions

    requested_weights = {}
    for s in C.STAGES:
        tot = sum(s.raw_weights.values())
        requested_weights[s.name] = {k: v / tot for k, v in s.raw_weights.items()}
    resolved_weights = {r.stage: r.resolved for r in resolutions}

    requested_demand = opus.lane_demand_tokens(requested_weights)
    floor_demand = opus.lane_demand_tokens(resolved_weights)
    log.info("lane_demand_computed", requested=requested_demand, floor_enforced=floor_demand)

    opus.review_candidates(candidate_ids, requested_demand=requested_demand,
                           floor_demand=floor_demand)
    dec_hash = opus.write_decision_log(C.LEDGER_DIR / "opus_decisions.jsonl")
    stage_hash = opus.write_stage_log(C.LEDGER_DIR / "opus_stage_resolutions.json")
    summary = opus.summary()
    log.info("opus_decisions_recorded", **summary, decision_log_sha=dec_hash[:12],
             stage_log_sha=stage_hash[:12])

    missing = [d for d in ("accept", "reject", "defer") if summary["counts"][d] == 0]
    if missing:
        log.fail("opus_decision_coverage", missing=missing)
        raise RuntimeError(f"OPUS never exercised these decisions: {missing}")
    log.pas("opus_decision_coverage", **summary["counts"],
            floor_overrides=summary["n_floor_overrides"])

    admitted_ids = sorted(set(base_ids) | set(opus.accepted_ids()))
    refused = set(opus.refused_ids())
    if refused & set(admitted_ids):
        raise RuntimeError("a refused candidate reached the admitted set")

    runtime_probe = fw.probe_runtime(set(admitted_ids))
    if not runtime_probe.get("raised"):
        log.fail("eval_firewall_runtime", probe=runtime_probe)
        raise RuntimeError("the runtime firewall failed to block held-out data")
    log.pas("eval_shard_blocked", mechanism="runtime_assertion",
            shard=runtime_probe["shard_id"])

    contaminated_ids = sorted({d["shard_id"] for d in fw.contaminated})
    if contaminated_ids and (set(contaminated_ids) & set(admitted_ids)):
        raise RuntimeError("a contaminated shard reached the admitted set")
    log.pas("eval_contamination_scan", planted=len(contaminants),
            detected=len(fw.contaminated), admitted_contaminated=0)

    fw_report = fw.report(admitted_ids).to_dict()
    fw_report["structural_probe"] = structural
    fw_report["runtime_probe"] = runtime_probe
    fw_report["planted_contaminants"] = [d.doc_id for d in contaminants]
    (C.ARTIFACTS / "firewall_report.json").write_text(
        json.dumps(fw_report, indent=1, sort_keys=True), encoding="utf-8")

    # -- 7. mixture + packing plans -------------------------------------------- #
    admitted_by_lane: dict[str, list[str]] = {l: [] for l in C.LANE_NAMES}
    for sid in admitted_ids:
        admitted_by_lane[reloaded_index.by_id(sid).lane].append(sid)
    for lane, ids in admitted_by_lane.items():
        if not ids:
            raise RuntimeError(f"lane {lane!r} has no admitted shards")

    plan = compile_mixture(reloaded_index, admitted_by_lane, resolutions, log=log)
    plan.write(C.MANIFEST_DIR)
    log.pas("mixture_compiled", stages=len(plan.stages), plan_hash=plan.plan_hash[:16],
            period=C.APPORTION_PERIOD,
            admitted_shards=sum(len(v) for v in admitted_by_lane.values()))

    packing_report = {
        "seq_len": C.SEQ_LEN,
        "lanes": {lane: p.stats() for lane, p in plan.lane_plans.items()},
        "mixture_plan_hash": plan.plan_hash,
    }
    (C.ARTIFACTS / "packing_report.json").write_text(
        json.dumps(packing_report, indent=1, sort_keys=True), encoding="utf-8")

    summary_blob = {
        "config_hash": config_hash,
        "tokenizer_hash": tok_hash,
        "stale_tokenizer_hash": stale_tok.content_hash,
        "manifest_index_hash": reloaded_index.index_hash,
        "mixture_plan_hash": plan.plan_hash,
        "n_shards": len(reloaded_index.shards),
        "n_candidates": len(candidate_ids),
        "admitted_shards": admitted_ids,
        "refused_candidates": sorted(refused),
        "opus": summary,
        "lane_demand": {"requested": requested_demand, "floor_enforced": floor_demand},
        "corpus_stats": reloaded_index.corpus_stats,
    }
    (C.ARTIFACTS / "prepare_summary.json").write_text(
        json.dumps(summary_blob, indent=1, sort_keys=True), encoding="utf-8")
    log.info("prepare_complete", tokenizer=tok_hash[:12],
             manifest_index=reloaded_index.index_hash[:12], mixture=plan.plan_hash[:12])
    return summary_blob


def artifacts_ready() -> bool:
    return (C.MANIFEST_DIR / "mixture_plan.json").exists() and C.TOKENIZER_PATH.exists()


def clean(paths: list[pathlib.Path]) -> None:
    import shutil
    for p in paths:
        p = pathlib.Path(p)
        if p.is_dir():
            for f in p.rglob("*.bin"):
                f.chmod(0o644)
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()
