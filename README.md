# TDES-V5 — Training Data Execution System

A small, complete, auditable training-data pipeline. It runs the whole path

```
documents → tokenized shards → manifests → mixture schedule → packing → batches
→ training → consumption ledger → learning ledger → checkpoint → crash → resume
→ replay → audit
```

on a real public corpus with a real (tiny) transformer, and then **proves** what
it did. The run deliberately kills itself with `SIGKILL` mid-step, resumes from
the last checkpoint, shows that the next batch is byte-for-byte the batch the
checkpoint said it would be, replays a historical interval and re-derives
identical hashes, forks a branch from an earlier checkpoint, and finishes by
recomputing every claim from the artifacts alone.

## Run it

```bash
pip install -r requirements.txt
python run_demo.py          # ≈60 s on 2 CPU cores; exit code 0 means the audit passed
python -m pytest tests -q   # 171 tests
```

No network access is needed: the corpus is vendored under `data/raw/`.
`scripts/fetch_corpus.py` refreshes it from the original public sources.

To check the stronger claim — that two independent clean runs produce the same
tokenizer, manifests, mixture plan and all 120 batches, byte for byte:

```bash
python scripts/verify_reproducibility.py   # ≈2 min; runs the demo twice and diffs
```

`evidence.json` records a `stream_fingerprint`: one SHA-256 over every
`(branch, step, plan_hash, batch_hash)` the run consumed. Two runs that agree on
that number consumed identical data in identical order.

Output lands in `submission_artifacts/`:

```
submission_artifacts/
  run.log            human-readable execution log
  events.jsonl       the same events, structured, one JSON object per line
  evidence.json      machine-readable evidence bundle
  evidence.md        the requirement table
  performance.json   throughput and packing efficiency
  manifests/         shard manifests, manifest index, mixture plan, packing plans
  ledgers/           consumption, learning, OPUS decisions, orphaned records
  checkpoints/       .pt payloads + hashed .json sidecars
  firewall_report.json  packing_report.json  replay_report_main.json
  fork_report.json      crash_marker.json    prepare_summary.json
```

---

## The one design decision everything else follows from

**The batch at step *N* is a pure function of `(mixture plan, packing plans,
master seed, branch, N)`.** There is no sampler state, no iterator to
fast-forward, no RNG to rewind.

That single property is what makes the four hard requirements cheap and exact
rather than approximate:

| Requirement | How it is satisfied |
| --- | --- |
| resume | ask for `plan_batch(ckpt.step + 1)` |
| replay | ask for `plan_batch(k)` for any historical `k` |
| fork | change the branch label; the stream diverges reproducibly |
| audit | the verifier recomputes any batch without trusting the ledger |

Two mechanisms deliver it:

1. **Precomputed packing plans.** Each lane's sequences are packed once, up
   front, into an ordered list stored as a hashed artifact
   (`manifests/packing_plan_<lane>.json`). Sequence *k* of a lane is an O(1)
   lookup — the packer never has to be replayed.
2. **A stateless permutation.** Within an epoch, lane order comes from an
   affine bijection on `range(n)` seeded by `(seed, branch, lane, epoch)`, so
   `perm(k)` is O(1) for any `k` and every index appears exactly once per epoch.
   `tests/test_determinism.py` checks the bijection property for ten domain
   sizes and checks the closed-form `lane_cursor` against brute-force counting.

The second half of the design is the mirror of the first: **evidence is
recomputed, never asserted.** `tdes/audit.py` imports nothing from the training
run. It opens the artifacts, re-derives each property, and records both the
verdict and the numbers it derived. A claim it cannot reconstruct fails exactly
like a false one.

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `tdes/corpus.py` | raw files → documents; deterministic split assignment by document id |
| `tdes/tokenizer.py` | byte-level BPE, trained on the train split only, frozen and hashed |
| `tdes/shards.py` | documents → immutable sealed shards; `ShardStore` for validated reads |
| `tdes/manifest.py` | manifest schema, hashing, two levels of validation, the manifest index |
| `tdes/firewall.py` | three independent eval/val exclusion mechanisms |
| `tdes/opus.py` | candidate admission cascade + protected-floor resolution |
| `tdes/mixture.py` | stages → weights → exact integer apportionment → seekable schedule |
| `tdes/packing.py` | three packing policies; attention / position / loss masks |
| `tdes/sampler.py` | `plan_batch(step)` — the pure function |
| `tdes/ledger.py` | append-only hash-chained ledgers with crash-safe truncation |
| `tdes/model.py` | tiny GPT (1.35 M params) + masked cross-entropy |
| `tdes/trainer.py` | the loop: fresh / resume / fork / crash |
| `tdes/checkpoint.py` | checkpoints pinned to ledger offsets and to an expected next batch |
| `tdes/replay.py` | interval reconstruction and branch comparison |
| `tdes/perf.py` | throughput recomputed from the ledgers |
| `tdes/audit.py` | 14 checks → `evidence.json` / `evidence.md` |

---

## Corpus and lanes

Four lanes from three public sources, split train / val / eval deterministically
by document id (6 % eval, 6 % val), 2 921 documents, 734 075 tokens across
52 shards.

| Lane | Source | Documents | Packing policy |
| --- | --- | --- | --- |
| `prose` | tinyshakespeare (public domain) | 341 | `concat_split` |
| `code` | CPython standard library (PSF) | 47 | `concat_split` |
| `docs` | CPython tutorial reST (PSF) | 537 | `bin_pack` |
| `instruct` | Stanford Alpaca (CC BY-NC 4.0) | 1 996 | `single_pad` |

### Shards are immutable

Each shard is written once, `chmod 0444`, and its SHA-256 recorded in a manifest
that also carries the tokenizer identity, the per-document content hashes and
each document's exact token span. Nothing reads a shard that has not been
validated first; `ShardStore` deep-validates on construction. Manifest
validation additionally proves that document spans **tile** the shard exactly —
no gap, no overlap, no trailing bytes.

### The tokenizer is frozen and trained on train data only

Fitting merges on held-out text is a leak, so the tokenizer records the exact
training document set (and its hash) and asserts `holdout_excluded`. Its content
hash is written into every shard manifest and re-verified on every load. The
file must also re-serialise to its own bytes, so editing the merge list makes the
file unloadable rather than silently different.

---

## Packing: three policies, and the masks that make them correct

| Policy | Behaviour | Utilisation in this run |
| --- | --- | --- |
| `concat_split` | concatenate the lane, cut at 256; never pads | **0.99999** |
| `bin_pack` | pack whole short documents until the next will not fit | **0.798** |
| `single_pad` | one document per sequence, prompt loss-masked | **0.439** |

Those numbers are reported rather than optimised. `single_pad` is genuinely
wasteful — that is what instruction tuning at fixed sequence length costs — and
`performance.json` breaks utilisation down per policy and per lane so the
trade-off is visible instead of hidden inside an aggregate.

Every materialised batch satisfies three invariants, enforced at construction
and re-checked by both the auditor (on 20 sampled batches, full re-materialisation)
and `tests/test_packing.py`:

- **Attention** is block-diagonal *and* causal: `allowed[i,j] ⟺ j ≤ i ∧ seg[i] = seg[j] ∧ both real`.
  Padding rows attend only to themselves so softmax stays defined, and their
  outputs are discarded by the loss mask. `tests/test_training.py` proves the
  isolation end-to-end by editing a token in one packed document and asserting
  the other document's logits are bit-identical — with a control case showing
  the leak *does* appear under a plain causal mask.
- **Position ids** restart at 0 at every segment boundary, because a segment is
  an attention block. When `concat_split` cuts a document, the document-relative
  offset survives in the segment's `pos_offset` for provenance.
- **The loss mask** is zero on padding, on each segment's first token (nothing
  precedes it to predict from), and on every instruction prompt token.

---

## Curriculum, protected floors and OPUS

The scheduling unit is the **sequence slot**. Weights are converted to integer
slot counts per 80-slot period by the largest-remainder method and then spread
smoothly inside the period, so the realised lane share over a stage equals the
planned share **exactly** — the audit compares them at `1e-9`, not with a
tolerance band.

| Stage | Steps | Requested | Resolved |
| --- | --- | --- | --- |
| foundation | 0–39 | prose .50 code .20 docs .25 instruct .05 | unchanged |
| technical | 40–79 | prose .25 code .35 docs .25 instruct .15 | unchanged |
| alignment | 80–119 | prose **.05** code .30 docs .20 instruct .45 | prose **.15**, rest renormalised |

The alignment stage deliberately requests less prose than its 0.15 protected
floor. OPUS refuses to compile it, raises prose to the floor, renormalises the
remaining lanes proportionally, and records the override. Floor resolution is
iterated to a fixed point, because raising one lane can push another under its
own floor.

### OPUS — the admission authority

OPUS ("Observe, Prioritise, Utility-score, Schedule") is the only component
allowed to decide what enters the mixture. Every candidate shard gets exactly
one terminal decision from a first-match cascade:

| Rule | Decision |
| --- | --- |
| `split_not_train` | reject |
| `manifest_invalid` | reject |
| `tokenizer_hash_mismatch` | reject |
| `holdout_contamination` | reject |
| `quality_below_floor` (< 0.30) | reject |
| `quality_marginal` (< 0.45) | defer |
| `lane_budget_exhausted` | defer |
| otherwise | accept |

then a second pass: if a lane's admitted candidate tokens fall below what the
**floor-enforced** demand requires, previously deferred candidates in that lane
are promoted, best score first, tagged `protected_floor_override` with the prior
decision and rule preserved.

Utility scores are computed from the shard's actual tokens — type/token ratio,
duplicate 8-gram rate, mean document length. Nothing is random and nothing is
hardcoded.

In this run: **28 candidates → 15 accept / 2 reject / 11 defer, 2 protected-floor
overrides**, five distinct rules fired. All four decision classes are exercised
by real inputs, not by a switch, because the corpus contains inputs designed to
trip them (below).

The invariant the audit checks is the strong one: **every refused candidate
appears in zero consumption records.**

---

## The evaluation firewall

Three independent mechanisms, each exercised by a deliberate attempt rather than
asserted:

1. **Structural exclusion** — `admissible_shards` drops anything whose split is
   not `train`. The demo tries to admit all 8 held-out shards; all 8 are refused
   and logged.
2. **Content-level contamination scan** — the corpus builder plants three
   verbatim copies of eval documents into the candidate pool, relabelled as
   train. All three are caught by content hash and rejected by OPUS. A run where
   the scan silently found nothing would prove nothing.
3. **Runtime assertion** — immediately before a batch can become loss-bearing,
   every span is checked against the admitted set. The demo probes it with a
   held-out shard and requires it to raise.

There is also a **superseded-tokenizer candidate**: one shard is genuinely built
with a different (1024-vocab) tokenizer. Its own bytes match its own manifest —
it is not structurally invalid — so it is rejected on *policy* by OPUS, and
`load_system` refuses to start if such a shard ever appears in the admitted set.

Post-hoc, the auditor scans all 128 consumption records and confirms 0 held-out
shard ids and 0 held-out document content hashes.

---

## Ledgers

Two append-only, hash-chained ledgers, `record_hash = sha256(prev_hash ‖ canonical_json(payload))`.
Altering any historical record invalidates every hash after it.

**`consumption.jsonl`** — one record per batch: exact token spans (shard,
document, range, `pos_offset`), lane composition, lane epochs, slot / real / pad /
loss-bearing token counts, packing utilisation, `plan_hash`, `batch_hash`.

**`learning.jsonl`** — one record per batch: total and per-sequence loss,
per-lane loss and token counts, grad norm, lr, step wall time, cumulative
tokens — **and `consumption_record_hash`**, which names the exact consumption
record the loss came from. The join is by content hash, not merely by step
number, so "this loss came from these tokens" is checkable rather than implied.

Every append is `flush` + `fsync`. A partially written final line is detected and
dropped when the file is reopened.

---

## Crash, resume, replay, fork

### Crash

The training phase runs in its own process and dies from
`os.kill(os.getpid(), SIGKILL)` inside step 71 — uncatchable, no cleanup, no
flush. `run_demo.py` asserts the child died from signal 9; a clean exit is
treated as a failed demonstration.

The kill lands **between the two ledger writes**: the consumption record for
step 71 is already fsynced, the learning record is not. In this run the crash
left consumption at 72 records and learning at 71. That inconsistency is the
thing recovery has to resolve, not one the demo arranges to avoid.

### Resume

A fresh process reloads the newest checkpoint (step 59), verifies the payload
hash and the restored weight hash, then rolls both ledgers back to the offsets
the checkpoint pinned — record **count** and chain **head**, so a mismatch is
detectable. The 12 consumption and 11 learning records written after the
checkpoint describe work whose model state did not survive; they are moved to
`ledgers/orphaned_*.jsonl` as forensic evidence rather than deleted.

The checkpoint recorded, at save time, the `batch_id`, `plan_hash` and
materialised `batch_hash` of step 60. The resumed run's first batch must match
all three or it aborts:

```
[PASS] resume_next_batch_matched | expected_batch_id=main-b000060 actual_batch_id=main-b000060
                                   expected_batch_hash=… actual_batch_hash=…
```

The audit then confirms the live ledger holds steps 0–119, each exactly once,
and that every orphaned step was re-executed exactly once — no skip, no
duplicate.

### Replay

A separate process reconstructs steps 24–39 from the mixture plan and sealed
shards alone, never reading the ledger to *build* anything, and compares batch
ids, plan hashes, content hashes and all 186 token spans. The auditor then
independently re-verifies a sample, and the test suite replays a *different*
interval (90–99) that the demo never touched.

### Fork

Branch `exp-instruct` starts from the step-39 checkpoint of `main` onto its own
run id, its own ledgers and its own lineage. Its checkpoints carry
`parent_run_id` and `fork_from_step`; its batches diverge from the parent's at
every step after the fork point (`fork_report.json`), and its ledger chain
verifies on its own.

---

## Throughput

Measured on 2 CPU cores. Every figure in `performance.json` is derived from the
ledgers — wall time from the learning ledger, token counts from the consumption
ledger — and the auditor re-derives all of them independently and compares. An
unreconstructible number fails the check.

| Metric | Value |
| --- | --- |
| steps | 120 |
| wall time | 30.0 s |
| tokens/s | 6 894 |
| **loss-bearing tokens/s** | **6 614** |
| packing utilisation | 0.842 |

Loss-bearing tokens/s is the number that matters: padding and masked prompt
tokens cost time and teach nothing.

---

## Evidence

`tdes/audit.py` runs 14 checks and writes `evidence.json` (with the derived
values for each) and `evidence.md` (the requirement table plus an artifact
inventory with SHA-256 of every file). All 14 pass:

| Requirement | Result |
| --- | --- |
| Tokenizer integrity | PASS |
| Shards, manifests and sealing | PASS |
| Evaluation firewall | PASS |
| Packing, masks and batch correctness | PASS |
| Mixture schedule and protected floors | PASS |
| OPUS audit trail | PASS |
| Consumption ledger integrity | PASS |
| Learning trace linked to source data | PASS |
| Checkpoints bound to ledger offsets | PASS |
| Crash recovery | PASS |
| Replay of a historical interval | PASS |
| Fork from an earlier checkpoint | PASS |
| Throughput and packing efficiency | PASS |
| End-to-end execution | PASS |

---

## Tests

171 tests. Most run against a synthetic corpus built in a temp directory, so a
failure points at the code rather than at the data; the integration module runs
against the real artifacts and skips if `run_demo.py` has not been run.

The tamper tests are the interesting ones — each corrupts something on purpose
and requires a refusal: flip one token in a shard, truncate a shard, edit a
manifest body, break span tiling, edit a packing plan, modify a ledger record,
delete a ledger record, leave a torn final write, present a wrong checkpoint
head. A hash that is never checked against a mutation is not evidence.

---

## Choices worth defending

**Lane weights control sequence slots, not tokens.** Slot-level apportionment is
exactly schedulable and exactly auditable; token-level shares would require
feedback control and would make the schedule non-seekable. Token shares are
reported alongside so nothing is hidden.

**Position ids are segment-local.** A packed document cannot attend outside its
own block, so its first token is at position 0 regardless of where it sits in the
sequence. The document-relative offset is kept in the span record for provenance.

**Rollback rather than roll-forward on resume.** Re-executing the 12 batches lost
to the crash is correct: the model state rolled back with them. Roll-forward
would mean applying gradients whose weights no longer exist.

**Crashing in a subprocess.** A caught exception is not a crash. Only `SIGKILL`
of a separate process proves that recovery reconstructs everything from disk.

**Rejected data is kept, not deleted.** Refused candidates, orphaned ledger
records and the crash marker all survive in the artifacts. A system that can only
show its successes cannot be audited.

## Repository notes

- `work/` (shards, frozen tokenizer) and `checkpoints/*.pt` are gitignored: they
  are large and fully regenerated by `python run_demo.py`. The hashed checkpoint
  **sidecars** are committed, so the checkpoint/ledger binding is inspectable
  without running anything.
- The vendored corpus in `data/raw/` is committed (2.3 MB) so the demo needs no
  network. Alpaca is CC BY-NC 4.0; the CPython material is PSF-licensed;
  tinyshakespeare is public domain.
