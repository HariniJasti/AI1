"""Tamper detection: manifests, shards, ledgers and checkpoints.

Every one of these tests corrupts something on purpose and asserts that the
system refuses to proceed.  A hash that is never checked against a mutation is
not evidence of anything.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tdes.ledger import EMPTY_CHAIN, Ledger, LedgerError, verify_chain_file
from tdes.manifest import ManifestError, ManifestIndex, ShardIntegrityError
from tdes.shards import ShardStore
from tdes.tokenizer import Tokenizer, TokenizerHashMismatch, train_bpe


class TestShardIntegrity:
    def test_clean_shards_validate(self, tiny_index, shard_dir):
        report = tiny_index.validate_all(shard_dir, deep=True)
        assert report["n_shards"] == len(tiny_index.shards)
        assert report["tokenizer_mismatched_shards"] == []

    def test_flipping_one_token_is_caught(self, tiny_index, shard_dir):
        m = tiny_index.by_id("prose-base-000")
        path = shard_dir / m.shard_file
        raw = np.fromfile(path, dtype=m.dtype)
        raw[3] += 1
        path.chmod(0o644)
        raw.tofile(path)
        with pytest.raises(ShardIntegrityError, match="shard bytes changed"):
            m.validate(shard_dir, deep=True)

    def test_truncating_a_shard_is_caught(self, tiny_index, shard_dir):
        m = tiny_index.by_id("code-base-000")
        path = shard_dir / m.shard_file
        raw = np.fromfile(path, dtype=m.dtype)[:-4]
        path.chmod(0o644)
        raw.tofile(path)
        with pytest.raises(ShardIntegrityError, match="bytes"):
            m.validate(shard_dir, deep=False)

    def test_editing_the_manifest_body_is_caught(self, tiny_index, shard_dir, tmp_path):
        m = tiny_index.by_id("docs-base-000")
        m.write(tmp_path)
        m.n_docs += 1                                   # lie about the contents
        with pytest.raises(ManifestError, match="modified"):
            m.validate(shard_dir, deep=False)

    def test_non_tiling_spans_are_caught(self, tiny_index, shard_dir):
        import dataclasses
        m = tiny_index.by_id("docs-base-000")
        m.docs[1] = dataclasses.replace(m.docs[1], tok_start=m.docs[1].tok_start + 1)
        m.manifest_hash = m.compute_hash()               # even with a consistent hash
        with pytest.raises(ManifestError, match="expected"):
            m.validate(shard_dir, deep=False)

    def test_index_detects_a_swapped_manifest(self, tiny_index, shard_dir, tmp_path):
        tiny_index.write(tmp_path)
        for m in tiny_index.shards:
            m.write(tmp_path)
        tiny_index.write(tmp_path)

        victim = tmp_path / "docs-base-000.json"
        blob = json.loads(victim.read_text())
        blob["docs"][0]["content_sha256"] = "0" * 64
        victim.write_text(json.dumps(blob))
        with pytest.raises(ManifestError):
            ManifestIndex.load(tmp_path)

    def test_store_refuses_unvalidated_shards(self, tiny_index, shard_dir):
        m = tiny_index.by_id("prose-base-000")
        path = shard_dir / m.shard_file
        path.chmod(0o644)
        np.fromfile(path, dtype=m.dtype)[:-2].tofile(path)
        with pytest.raises(ShardIntegrityError):
            ShardStore(tiny_index, shard_dir, deep=True)


@pytest.fixture(scope="module")
def tok():
    return train_bpe(["hello world hello there", "the quick brown fox jumps"],
                     320, {"n_docs": 2, "splits_used": ["train"]})


class TestTokenizerIntegrity:
    def test_hash_is_stable(self, tok):
        assert tok.content_hash == tok.content_hash

    def test_round_trip(self, tok, tmp_path):
        p = tmp_path / "tokenizer.json"
        h = tok.save(p)
        back = Tokenizer.load(p, expect_hash=h)
        assert back.content_hash == h
        assert back.merges == tok.merges

    def test_wrong_expected_hash_raises(self, tok, tmp_path):
        p = tmp_path / "tokenizer.json"
        tok.save(p)
        with pytest.raises(TokenizerHashMismatch):
            Tokenizer.load(p, expect_hash="0" * 64)

    def test_editing_merges_is_refused(self, tok, tmp_path):
        """Dropping a merge changes the vocabulary, so the file no longer

        re-serialises to its own bytes and the load is refused outright -- the
        caller never gets a tokenizer object to misuse.
        """
        p = tmp_path / "tokenizer.json"
        tok.save(p)
        blob = json.loads(p.read_text())
        blob["merges"] = blob["merges"][:-1]
        blob["n_merges"] -= 1
        p.write_text(json.dumps(blob, sort_keys=True, separators=(",", ":")))
        with pytest.raises(ValueError, match="canonical form"):
            Tokenizer.load(p)

    def test_editing_the_train_manifest_changes_the_hash(self, tok, tmp_path):
        p = tmp_path / "tokenizer.json"
        h = tok.save(p)
        blob = json.loads(p.read_text())
        blob["train_manifest"]["n_docs"] = 999
        p.write_text(json.dumps(blob, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=True))
        assert Tokenizer.load(p).content_hash != h

    def test_encode_decode_round_trip(self, tok):
        for s in ["hello world", "the quick brown fox", "unseen ÜNICODE ☃ text 123"]:
            assert tok.decode(tok.encode(s)) == s

    def test_training_is_deterministic(self):
        texts = ["alpha beta alpha gamma", "beta beta gamma delta"]
        a = train_bpe(texts, 300, {"n": 1})
        b = train_bpe(texts, 300, {"n": 1})
        assert a.content_hash == b.content_hash


class TestLedger:
    def test_chain_links(self, tmp_path):
        led = Ledger(tmp_path / "l.jsonl", "l")
        first = led.append({"step": 0})
        second = led.append({"step": 1})
        assert first["prev_hash"] == EMPTY_CHAIN
        assert second["prev_hash"] == first["record_hash"]
        assert led.verify_chain()["verified"]

    def test_tampering_breaks_the_chain(self, tmp_path):
        path = tmp_path / "l.jsonl"
        led = Ledger(path, "l")
        for i in range(5):
            led.append({"step": i, "payload": i * 2})
        lines = path.read_text().strip().split("\n")
        rec = json.loads(lines[2])
        rec["payload"] = 999
        lines[2] = json.dumps(rec, sort_keys=True)
        path.write_text("\n".join(lines) + "\n")
        result = verify_chain_file(path, "l")
        assert not result["verified"] and result["failed_at"] == 2

    def test_deleting_a_record_breaks_the_chain(self, tmp_path):
        path = tmp_path / "l.jsonl"
        led = Ledger(path, "l")
        for i in range(5):
            led.append({"step": i})
        lines = path.read_text().strip().split("\n")
        del lines[3]
        path.write_text("\n".join(lines) + "\n")
        assert not verify_chain_file(path, "l")["verified"]

    def test_torn_final_write_is_recovered(self, tmp_path):
        path = tmp_path / "l.jsonl"
        led = Ledger(path, "l")
        for i in range(4):
            led.append({"step": i})
        with open(path, "a") as fh:
            fh.write('{"step": 4, "prev_ha')          # killed mid-write
        reopened = Ledger(path, "l")
        assert len(reopened) == 4
        assert reopened.torn_records_dropped() == 1
        assert reopened.verify_chain()["verified"]

    def test_truncate_rolls_back_and_preserves_orphans(self, tmp_path):
        path = tmp_path / "l.jsonl"
        led = Ledger(path, "l")
        marks = [led.append({"step": i}) for i in range(10)]
        offset = {"count": 6, "head": marks[5]["record_hash"]}
        out = led.truncate_to(offset["count"], offset["head"], orphan_dir=tmp_path)
        assert out["kept"] == 6 and out["dropped"] == 4
        assert out["dropped_steps"] == [6, 7, 8, 9]
        assert (tmp_path / "orphaned_l.jsonl").exists()
        assert len(Ledger(path, "l")) == 6
        assert Ledger(path, "l").verify_chain()["verified"]

    def test_truncate_rejects_a_head_mismatch(self, tmp_path):
        led = Ledger(tmp_path / "l.jsonl", "l")
        for i in range(5):
            led.append({"step": i})
        with pytest.raises(LedgerError, match="does not match"):
            led.truncate_to(3, "0" * 64)

    def test_truncate_rejects_a_short_ledger(self, tmp_path):
        led = Ledger(tmp_path / "l.jsonl", "l")
        led.append({"step": 0})
        with pytest.raises(LedgerError, match="lost durable data"):
            led.truncate_to(5, "0" * 64)

    def test_appending_after_truncation_continues_the_chain(self, tmp_path):
        path = tmp_path / "l.jsonl"
        led = Ledger(path, "l")
        marks = [led.append({"step": i}) for i in range(6)]
        led.truncate_to(4, marks[3]["record_hash"], orphan_dir=tmp_path)
        led.append({"step": 4})
        assert led.verify_chain()["verified"]
        assert [r["step"] for r in led.records] == [0, 1, 2, 3, 4]
