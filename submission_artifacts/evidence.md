# TDES-V5 Evidence Bundle

**Overall: PASS** (14/14 checks passed)

Every row below was produced by `tdes/audit.py`, which reads only the generated
artifacts and recomputes the property from scratch. No verdict in this file is
written by the training run itself.

## Identity

| Item | Hash |
| --- | --- |
| config_hash | `932c4099fd5aed50664dc8e5ce60b241857d71b54f1085aa7c792088af42a666` |
| tokenizer_hash | `8f804608b5987830eb433ebe599be5547da5de334dd4e2e09995b65f984a499e` |
| manifest_index_hash | `a53b83e662f32352f37722cb7060a1419c260e09a2db981e7d0f5b9b789bebb6` |
| mixture_plan_hash | `874360f2f8a99094ec7ea9a2374413103e640a829edc1b84ae5df09296073c21` |
| policy_version | `opus-policy-1.3.0` |
| stream_fingerprint | `ec88069ba7f5f5a3c6130578c70127583a172c3bd190f7ad899da54c55a9c279` |

## Requirements

| Requirement | Result | Evidence |
| --- | --- | --- |
| Tokenizer integrity | **PASS** | Manifest record — `work/tokenizer.json, manifests/manifest_index.json, ledgers/opus_decisions.jsonl` |
| Shards, manifests and sealing | **PASS** | Shard manifests + re-hash — `manifests/, work/shards/` |
| Evaluation firewall | **PASS** | Blocked-shard event — `firewall_report.json, ledgers/consumption*.jsonl` |
| Packing, masks and batch correctness | **PASS** | Packed-batch report — `packing_report.json, manifests/packing_plan_*.json, ledgers/consumption.jsonl` |
| Mixture schedule and protected floors | **PASS** | Planned versus actual shares — `manifests/mixture_plan.json, ledgers/consumption.jsonl, ledgers/opus_stage_resolutions.json` |
| OPUS audit trail | **PASS** | Candidate decision records — `ledgers/opus_decisions.jsonl, ledgers/opus_stage_resolutions.json, ledgers/consumption*.jsonl` |
| Consumption ledger integrity | **PASS** | Consumption ledger chain — `ledgers/consumption.jsonl` |
| Learning trace linked to source data | **PASS** | Loss linked to source data — `ledgers/learning.jsonl, ledgers/consumption.jsonl` |
| Checkpoints bound to ledger offsets | **PASS** | Checkpoint sidecars — `checkpoints/` |
| Crash recovery | **PASS** | Expected and resumed batch ids — `crash_marker.json, ledgers/orphaned_consumption_main.jsonl, run.log:resume_next_batch_matched, ledgers/consumption.jsonl` |
| Replay of a historical interval | **PASS** | Original and replay hashes — `replay_report_main.json, ledgers/consumption.jsonl` |
| Fork from an earlier checkpoint | **PASS** | Branch lineage records — `fork_report.json, checkpoints/, ledgers/consumption_*.jsonl` |
| Throughput and packing efficiency | **PASS** | Performance report — `performance.json, ledgers/` |
| End-to-end execution | **PASS** | Execution log — `run.log, events.jsonl, submission_artifacts/` |

## What each check verified

### Tokenizer integrity — **PASS**

tokenizer.json re-hashes to 8f804608b5987830, matching the manifest index; trained on the train split only; 1 shard(s) carry a different tokenizer hash and every one was rejected by OPUS and kept out of the admitted set

Evidence: `work/tokenizer.json`, `manifests/manifest_index.json`, `ledgers/opus_decisions.jsonl`

### Shards, manifests and sealing — **PASS**

52/52 shards re-hashed byte for byte against their manifests; document spans tile every shard exactly; all files sealed 0444; manifest index hash recomputes to a53b83e662f32352

Evidence: `manifests/`, `work/shards/`

### Evaluation firewall — **PASS**

8/8 held-out shards refused structurally; the runtime assertion raised on a deliberate probe; 3 planted contaminant document(s) detected by content hash and 0 admitted; 128 consumption records contain 0 held-out shards and 0 held-out document hashes

Evidence: `firewall_report.json`, `ledgers/consumption*.jsonl`

### Packing, masks and batch correctness — **PASS**

20 batches re-materialised from sealed shards: 160 sequences, 239 segments, 35177 real tokens. Attention is block-diagonal and causal, position ids restart at every segment, loss masks exclude padding, prompt prefixes and segment-initial tokens. Recomputed batch hashes and token counts equal the ledger; 3 distinct packing policies in use

Evidence: `packing_report.json`, `manifests/packing_plan_*.json`, `ledgers/consumption.jsonl`

### Mixture schedule and protected floors — **PASS**

realised lane shares equal the apportioned plan exactly in all 3 stages; every lane stayed at or above its protected floor; 1 floor override(s) recorded, each resolving to the floor value

Evidence: `manifests/mixture_plan.json`, `ledgers/consumption.jsonl`, `ledgers/opus_stage_resolutions.json`

### OPUS audit trail — **PASS**

28 candidates, each with exactly one terminal decision (15 accept / 2 reject / 11 defer, 2 protected-floor override); 13 refused candidates appear in 0 consumption records; every accepted candidate is in the admitted set; rules fired: holdout_contamination, lane_budget_exhausted, meets_policy, protected_floor_override, tokenizer_hash_mismatch

Evidence: `ledgers/opus_decisions.jsonl`, `ledgers/opus_stage_resolutions.json`, `ledgers/consumption*.jsonl`

### Consumption ledger integrity — **PASS**

hash chain verified over 120 records; steps 0..119 each appear exactly once, in order, with no gaps and no duplicate batch ids; branch ledgers verified: exp-instruct

Evidence: `ledgers/consumption.jsonl`

### Learning trace linked to source data — **PASS**

120 learning records, each joined to its consumption record by both batch id and the consumption record's chain hash; per-lane loss token counts reconcile with the batch composition; mean loss fell from 8.2401 to 6.8307

Evidence: `ledgers/learning.jsonl`, `ledgers/consumption.jsonl`

### Checkpoints bound to ledger offsets — **PASS**

7 checkpoints: sidecar hashes valid, payload hashes match, each pinned to a ledger offset whose chain head matches the record at that offset; 6 expected-next-batch pins independently recomputed from the mixture plan and found identical

Evidence: `checkpoints/`

### Crash recovery — **PASS**

the run was killed with SIGKILL inside step 71 after 72 consumption and 71 learning records had been fsynced. On resume the ledgers were rolled back to the checkpointed offset, orphaning steps [60, 61, 62]..[71] (12 consumption, 11 learning records preserved separately), the run restarted at step 60, and the first batch produced matched the checkpoint's expected batch id, plan hash and content hash. Every orphaned step was re-executed exactly once and the live ledger holds steps 0..119 with no gap and no duplicate.

Evidence: `crash_marker.json`, `ledgers/orphaned_consumption_main.jsonl`, `run.log:resume_next_batch_matched`, `ledgers/consumption.jsonl`

### Replay of a historical interval — **PASS**

steps 24..39 were reconstructed in a separate process from the mixture plan and sealed shards alone: 16 batch ids, plan hashes, content hashes and 186 token spans all identical to the original run; the auditor independently re-verified 4 of them

Evidence: `replay_report_main.json`, `ledgers/consumption.jsonl`

### Fork from an earlier checkpoint — **PASS**

branch exp-instruct was started from checkpoint step 39 of main; its checkpoints record the parent run id and fork step, its ledger chain verifies independently, and its batches diverge from the parent's after the fork point (8 divergent steps)

Evidence: `fork_report.json`, `checkpoints/`, `ledgers/consumption_*.jsonl`

### Throughput and packing efficiency — **PASS**

main run: 120 steps in 34.0244s -> 6084.671 tokens/s, 5837.936 loss-bearing tokens/s, packing utilisation 0.8424. Every figure was recomputed from the ledgers by the auditor and matched performance.json

Evidence: `performance.json`, `ledgers/`

### End-to-end execution — **PASS**

a single command produced the whole pipeline: 52 shards, 120 consumed batches over 3 stages, 7 checkpoints, one crash, one resume, one replay, one fork and this audit; 171 structured events logged, 0 FAIL events

Evidence: `run.log`, `events.jsonl`, `submission_artifacts/`

## Artifact inventory

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `checkpoints/ckpt_exp-instruct_step000047.json` | 1863 | `2d486c2f347b2d041e396bdb5c88bce2…` |
| `checkpoints/ckpt_exp-instruct_step000047.pt` | 16200256 | `46d02012c29edb0c42fe5ca0455d2b3d…` |
| `checkpoints/ckpt_main_step000019.json` | 1792 | `c1209ee2d635aedaf655a86c8e7c5239…` |
| `checkpoints/ckpt_main_step000019.pt` | 16198984 | `056aaca70807a699c222f941d1e98258…` |
| `checkpoints/ckpt_main_step000039.json` | 1816 | `a701570768059711af55d9d827478986…` |
| `checkpoints/ckpt_main_step000039.pt` | 16198984 | `847dbf4f855f6d7e4413bdc12776009b…` |
| `checkpoints/ckpt_main_step000059.json` | 1813 | `9c2bc2de436c09b7699fba5c6e3ffa8a…` |
| `checkpoints/ckpt_main_step000059.pt` | 16198984 | `f0f6684815a0605fe8f71b638ecb064b…` |
| `checkpoints/ckpt_main_step000079.json` | 1816 | `d99f8afa252c31a584c9ef320caa2cb3…` |
| `checkpoints/ckpt_main_step000079.pt` | 16198984 | `314bfb331075790fb57fd3dd12b7b252…` |
| `checkpoints/ckpt_main_step000099.json` | 1820 | `a5a213621c510e45c6a5020a104f2838…` |
| `checkpoints/ckpt_main_step000099.pt` | 16198984 | `638412a7c063d301d244a465b5085473…` |
| `checkpoints/ckpt_main_step000119.json` | 1461 | `1511bc92f797fb178163a3d87f0f4fe0…` |
| `checkpoints/ckpt_main_step000119.pt` | 16198984 | `7623332803897337bb3af29d7ffca2b8…` |
| `crash_marker.json` | 176 | `5c543357a85177ac11ba3a276d321da7…` |
| `events.jsonl` | 49152 | `be7a64749c8dc68b8a358c8529fb98bf…` |
| `firewall_report.json` | 4258 | `85a7c6ebe51dc4176622d5388625a0a2…` |
| `fork_report.json` | 464 | `21b03bb220e0ca9edc7c3ea129fb2e9f…` |
| `ledgers/consumption.jsonl` | 365933 | `a839e1924f3b28a367c1b35e5040c08d…` |
| `ledgers/consumption_exp-instruct.jsonl` | 24689 | `a894dd3b0da922937f483bb83aa95c30…` |
| `ledgers/learning.jsonl` | 139461 | `05e554de431984f18033833e43e19821…` |
| `ledgers/learning_exp-instruct.jsonl` | 9527 | `b59f5f71b0d11428f55177b84982aa06…` |
| `ledgers/opus_decisions.jsonl` | 19842 | `49f369be72fcd9709c94a5c8ed350a98…` |
| `ledgers/opus_stage_resolutions.json` | 1176 | `46f9975ed2d7e7cace84782924dc125d…` |
| `ledgers/orphaned_consumption_main.jsonl` | 37249 | `683dcdbee584f6e1bc31d5186d6f6992…` |
| `ledgers/orphaned_learning_main.jsonl` | 12945 | `bf3d17959bdc524a2dee4c4c2d0dcf6e…` |
| `manifests/code-base-000.json` | 2379 | `a2b525dec7c44fb316bbb198dd09241e…` |
| `manifests/code-base-001.json` | 2405 | `522c428919944296d8eb8e974e7e58b5…` |
| `manifests/code-base-002.json` | 2359 | `71c9ccb6f352e891897c0d68bff09897…` |
| `manifests/code-base-003.json` | 1849 | `757a178ebce185390ca050a5ea3dfdbc…` |
| `manifests/code-cand-000.json` | 2644 | `7fb8862ea2f11396a9b64cd9bcb569c4…` |
| `manifests/code-cand-001.json` | 2636 | `e2865a1be6a07bd21976bddc46067ce7…` |
| `manifests/code-cand-contaminated.json` | 1438 | `9e7c87cc4251b86a6a700ee9eab01ade…` |
| `manifests/code-cand-stale-tokenizer.json` | 2124 | `ac132bbfb4b32e67c2784a49466f7e30…` |
| `manifests/code-eval-000.json` | 1314 | `dba7cc9ebea148dd308c73efafd7ab31…` |
| `manifests/code-val-000.json` | 1044 | `682b125df46e19adeb71bba951ffc367…` |
| `manifests/docs-base-000.json` | 23862 | `8e6ad451ecd1c98648799dcbd0019a96…` |
| `manifests/docs-base-001.json` | 24550 | `1dddca9e1500c3164fc992e251e7b214…` |
| `manifests/docs-base-002.json` | 24144 | `ff5c3b19a0548d2a5a097c14fc372014…` |
| `manifests/docs-base-003.json` | 23892 | `d07979c0f4af0d4659d679934623936b…` |
| `manifests/docs-cand-000.json` | 5130 | `34a3cb5edd8bee579c5afe868eee680e…` |
| `manifests/docs-cand-001.json` | 5212 | `75feec77084e3a0b9748ebad6cd23806…` |
| `manifests/docs-cand-002.json` | 5290 | `e6c4a8b6379cc4755304092e71857cbd…` |
| `manifests/docs-cand-003.json` | 5292 | `086f5153b74ad2f1ea45803e329dacd7…` |
| `manifests/docs-cand-004.json` | 5124 | `bf2598560e15bc1b716b59a0c2d6bd8c…` |
| `manifests/docs-cand-005.json` | 5284 | `fce139ae4094db7b1959ceacd8908924…` |
| `manifests/docs-cand-006.json` | 5218 | `7f16327976859a53c82ba63cf41afc86…` |
| `manifests/docs-cand-007.json` | 3482 | `c2857c74b398eb35a2ff88035888546d…` |
| `manifests/docs-eval-000.json` | 10211 | `308ea419cd1ee81713297c83b4b84eda…` |
| `manifests/docs-val-000.json` | 9381 | `dd4d806a492b2027bc3b51667b9c8bfd…` |
| `manifests/instruct-base-000.json` | 85395 | `7907aad68e8074c661f7affbee036488…` |
| `manifests/instruct-base-001.json` | 85391 | `8307885cc3e51ce553b78fa32b1ecbbd…` |
| `manifests/instruct-base-002.json` | 85377 | `25bbc085d70fcf70685abbc6b3bf3638…` |
| `manifests/instruct-base-003.json` | 85420 | `57014c4621eff7de5eb3c8edb503d1bc…` |
| `manifests/instruct-cand-000.json` | 14531 | `5f2100547c585e87af008c40fcb0d4c3…` |
| `manifests/instruct-cand-001.json` | 14540 | `a5fb10ea339561c3ac50411e77f7103f…` |
| `manifests/instruct-cand-002.json` | 14531 | `903bb8f4d039c868d3f4a3c7d24f97e0…` |
| `manifests/instruct-cand-003.json` | 14528 | `13104bedeeb64305c73ef35a3d86d187…` |
| `manifests/instruct-cand-004.json` | 14529 | `3c39101866b5ff5aef2a0177e46a93cd…` |
| `manifests/instruct-cand-005.json` | 14532 | `d2bd418615ce47ab4ea681473e74653d…` |
| `manifests/instruct-cand-006.json` | 14544 | `3534a133bd4d84b411f644d5f67ebfa9…` |
| `manifests/instruct-cand-007.json` | 12745 | `50b32ae27d35b73845bad655cc992014…` |
| `manifests/instruct-eval-000.json` | 32221 | `ab45acd864bf54213ff285bd00ef6b70…` |
| `manifests/instruct-val-000.json` | 29875 | `af26bd872b71ca4aac49fb7366973403…` |
| `manifests/manifest_index.json` | 16219 | `2f8831268de80f7164e750339fea240c…` |
| `manifests/mixture_plan.json` | 7734 | `79948e15ea5178abae4906b1c20bf5df…` |
| `manifests/packing_plan_code.json` | 7875 | `61699b9b632e45d6bb3a4163452ba02b…` |
| `manifests/packing_plan_docs.json` | 9949 | `1515437cdf010eab87e1e053c9ffcb34…` |
| `manifests/packing_plan_instruct.json` | 34963 | `586e2745a98eda7238a7e10fb0194ab8…` |
| `manifests/packing_plan_prose.json` | 32381 | `fd184e21191eca1ae3d17fc50b39ef92…` |
| `manifests/prose-base-000.json` | 14862 | `f7949c4efd798ab6e9b7209093861235…` |
| `manifests/prose-base-001.json` | 14864 | `79b6e3ef11ca99d1f83af2c74b6ea816…` |
| `manifests/prose-base-002.json` | 14862 | `6e6bdd82be155f220c117aa14a13aabf…` |
| `manifests/prose-base-003.json` | 14612 | `d48eeb0f093ee5750424a72952674a84…` |
| `manifests/prose-cand-000.json` | 2765 | `ae694e97e26ef1d4a9752823bf935159…` |
| `manifests/prose-cand-001.json` | 2765 | `f60f998ee54aea25e1863b4492732ed1…` |
| `manifests/prose-cand-002.json` | 2765 | `55012f643c383e55390fe453b192abeb…` |
| `manifests/prose-cand-003.json` | 2765 | `c85332b187238a1af7e7d13ef028dc37…` |
| `manifests/prose-cand-004.json` | 2765 | `6afd7ad88cdbda89d99bcf2aaf958879…` |
| `manifests/prose-cand-005.json` | 2765 | `2223a047acbf6089f9db181b8e0ddb36…` |
| `manifests/prose-cand-006.json` | 2765 | `b68b3315fa9056abdc288edbe47ed9e5…` |
| `manifests/prose-cand-007.json` | 2015 | `7f34f8b07b4e38f832fae48eeb2b8e1c…` |
| `manifests/prose-eval-000.json` | 6293 | `5bfab6b6f2c793845d4c1ef406e3fbea…` |
| `manifests/prose-val-000.json` | 6038 | `3020305b5e9d81d5b772cd89996b64b3…` |
| `packing_report.json` | 1442 | `fa89e03aebcd604bdbe15f9ba5dbdbb7…` |
| `performance.json` | 5445 | `a001d3451c88fe50586f40a758840ea7…` |
| `prepare_summary.json` | 2630 | `e45cc120080064faf1624e24bdd3fe26…` |
| `replay_report_main.json` | 9029 | `1852c18ec3fa48a8fa27155b8dec7bc5…` |
| `run.log` | 31557 | `fc05e1fc168c50820707debb6cbe3667…` |
| `run_config.json` | 2004 | `12a32bb056c90721a61cb01a4190b5b4…` |
| `segment_prepare.json` | 2630 | `e45cc120080064faf1624e24bdd3fe26…` |
| `segment_replay.json` | 9029 | `1852c18ec3fa48a8fa27155b8dec7bc5…` |
| `segment_run-b.json` | 10424 | `83c3519681960d2dee160a5daa2e89c9…` |
| `segment_run-c.json` | 1591 | `8d23bc870849a3d946725c051e5428fe…` |
