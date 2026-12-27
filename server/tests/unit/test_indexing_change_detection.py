from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from kumc_agent.domain.models.document import Document
from kumc_agent.features.indexing.change_detection import (
    SOURCE_MANIFEST_SCHEMA_VERSION,
    SourceChangeSummary,
    SourceStateManifest,
    build_source_manifest,
    compare_source_manifests,
    load_source_manifest,
    retain_source_tombstones,
)
from kumc_agent.features.indexing.service import IndexingService


_UTC = timezone.utc


def _document(
    document_id: str = "doc-1",
    *,
    text: str = "本文",
    revision: str = "revision-1",
    acl_hash: str = "acl-1",
    metadata: dict[str, object] | None = None,
) -> Document:
    merged_metadata: dict[str, object] = {
        "source_revision": revision,
        "access_scope": {
            "visibility": "allowed_guilds",
            "source_guild_id": "guild-1",
            "source_acl_hash": acl_hash,
        },
        "channel_name": "general",
    }
    if metadata:
        merged_metadata.update(metadata)
    return Document(
        id=document_id,
        text=text,
        source_type="discord_message",
        source_name=f"messages/{document_id}.jsonl",
        metadata=merged_metadata,
    )


def _manifest(
    *documents: Document,
    config: object | None = None,
) -> SourceStateManifest:
    return build_source_manifest(
        documents=documents,
        config_payload=(
            config
            if config is not None
            else {
                "chunking": {"size": 384, "overlap": 64},
                "embedding": {
                    "provider": "local",
                    "model": "test-model",
                    "dimensions": 3,
                },
            }
        ),
    )


class IndexingChangeDetectionTests(unittest.TestCase):
    def test_tombstone_set_change_is_an_index_change(self) -> None:
        summary = SourceChangeSummary(tombstones_changed=True)

        self.assertTrue(summary.has_changes)
        self.assertTrue(summary.as_payload()["tombstones_changed"])

    def test_fingerprint_is_stable_across_document_and_mapping_order(self) -> None:
        first = _document(
            "doc-a",
            metadata={
                "nested": {"beta": 2, "alpha": 1},
                "index_input_hash": "input-a",
            },
        )
        second = _document(
            "doc-b",
            metadata={
                "index_input_hash": "input-b",
                "nested": {"alpha": 1, "beta": 2},
            },
        )
        config_a = {
            "stages": {"summary": True, "second_recursive": True},
            "chunking": {"overlap": 64, "size": 384},
        }
        config_b = {
            "chunking": {"size": 384, "overlap": 64},
            "stages": {"second_recursive": True, "summary": True},
        }

        manifest_a = _manifest(first, second, config=config_a)
        manifest_b = _manifest(second, first, config=config_b)

        self.assertEqual(manifest_a.fingerprint, manifest_b.fingerprint)
        self.assertEqual(manifest_a.config_hash, manifest_b.config_hash)
        self.assertEqual(
            [item.document_id for item in manifest_a.items],
            ["doc-a", "doc-b"],
        )
        summary = compare_source_manifests(previous=manifest_a, current=manifest_b)
        self.assertFalse(summary.has_changes)
        self.assertEqual(summary.unchanged, 2)

    def test_volatile_refresh_metadata_does_not_change_fingerprint(self) -> None:
        before = _document(
            metadata={
                "file_mtime": "2026-08-03T00:00:00+00:00",
                "updated_at": "2026-08-03T00:00:00+00:00",
                "source_sync_id": "discord-sync-old",
                "observed_at": "2026-08-03T00:00:00+00:00",
                "pending_index_publish": True,
                "publication": {
                    "status": "pending",
                    "published_at": "",
                },
            }
        )
        after = _document(
            metadata={
                "file_mtime": "2026-08-04T00:00:00+00:00",
                "updated_at": "2026-08-04T00:00:00+00:00",
                "source_sync_id": "discord-sync-new",
                "observed_at": "2026-08-04T00:00:00+00:00",
                "pending_index_publish": False,
                "publication": {
                    "status": "published",
                    "published_at": "2026-08-04T00:05:00+00:00",
                },
            }
        )

        previous = _manifest(before)
        current = _manifest(after)
        summary = compare_source_manifests(previous=previous, current=current)

        self.assertEqual(previous.fingerprint, current.fingerprint)
        self.assertFalse(summary.has_changes)
        self.assertEqual(summary.unchanged, 1)

    def test_jsonl_index_input_hash_detects_per_record_metadata_change(self) -> None:
        previous = _manifest(
            _document(
                text="集約本文は同じ",
                metadata={"index_input_hash": "jsonl-input-v1"},
            )
        )
        current = _manifest(
            _document(
                text="集約本文は同じ",
                metadata={"index_input_hash": "jsonl-input-v2"},
            )
        )

        summary = compare_source_manifests(previous=previous, current=current)

        self.assertEqual(previous.items[0].content_hash, "jsonl-input-v1")
        self.assertEqual(current.items[0].content_hash, "jsonl-input-v2")
        self.assertTrue(summary.has_changes)
        self.assertEqual(summary.updated, 1)
        self.assertEqual(summary.permission_changed, 0)

    def test_raw_jsonl_hashes_every_record_and_ignores_sync_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.jsonl"
            records = [
                {
                    "text": "1件目",
                    "metadata": {
                        "message_id": "1",
                        "author_name": "変更前",
                        "source_sync_id": "sync-1",
                        "source_channel_revision": "channel-v1",
                        "source_acl_hash": "acl-v1",
                        "access_scope": {"source_acl_hash": "acl-v1"},
                    },
                },
                {
                    "text": "2件目",
                    "metadata": {
                        "message_id": "2",
                        "author_name": "固定",
                        "source_channel_revision": "channel-v1",
                        "source_acl_hash": "acl-v1",
                        "access_scope": {"source_acl_hash": "acl-v1"},
                    },
                },
            ]
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in records)
                + "\n",
                encoding="utf-8",
            )
            _, before, _ = IndexingService._read_raw_document(path)  # noqa: SLF001

            records[0]["metadata"]["source_sync_id"] = "sync-2"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in records)
                + "\n",
                encoding="utf-8",
            )
            _, sync_only, _ = IndexingService._read_raw_document(path)  # noqa: SLF001
            self.assertEqual(
                before["index_input_hash"],
                sync_only["index_input_hash"],
            )

            for record in records:
                record["metadata"]["source_channel_revision"] = "channel-v2"
                record["metadata"]["source_acl_hash"] = "acl-v2"
                record["metadata"]["access_scope"] = {
                    "source_acl_hash": "acl-v2"
                }
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in records)
                + "\n",
                encoding="utf-8",
            )
            text, acl_only, _ = IndexingService._read_raw_document(path)  # noqa: SLF001
            self.assertEqual(
                before["index_input_hash"],
                acl_only["index_input_hash"],
            )
            permission_summary = compare_source_manifests(
                previous=_manifest(
                    _document(
                        text=text,
                        metadata=before,
                    )
                ),
                current=_manifest(
                    _document(
                        text=text,
                        metadata=acl_only,
                    )
                ),
            )
            self.assertEqual(permission_summary.permission_changed, 1)

            records[0]["metadata"]["author_name"] = "変更後"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in records)
                + "\n",
                encoding="utf-8",
            )
            _, changed, _ = IndexingService._read_raw_document(path)  # noqa: SLF001
            self.assertNotEqual(
                before["index_input_hash"],
                changed["index_input_hash"],
            )

    def test_raw_jsonl_rejects_invalid_or_malformed_rows(self) -> None:
        invalid_rows = (
            "{not-json}\n",
            '[]\n',
            '{"metadata": {}}\n',
            '{"text": "   ", "metadata": {}}\n',
            '{"text": "ok"}\n',
            '{"text": "ok", "metadata": []}\n',
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.jsonl"
            for value in invalid_rows:
                with self.subTest(value=value):
                    path.write_text(value, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        IndexingService._read_raw_document(path)  # noqa: SLF001

    def test_raw_document_rejects_invalid_metadata_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "document.md"
            path.write_text("本文", encoding="utf-8")
            sidecar = path.with_suffix(path.suffix + ".meta.json")

            sidecar.write_text("{not-json}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sidecar"):
                IndexingService._read_raw_document(path)  # noqa: SLF001

            sidecar.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "object"):
                IndexingService._read_raw_document(path)  # noqa: SLF001

    def test_raw_text_rejects_invalid_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "document.md"
            path.write_bytes(b"valid-prefix\xffinvalid")

            with self.assertRaises(UnicodeDecodeError):
                IndexingService._read_raw_document(path)  # noqa: SLF001

    def test_content_revision_acl_and_config_changes_are_classified(self) -> None:
        baseline = _manifest(_document())

        content_summary = compare_source_manifests(
            previous=baseline,
            current=_manifest(_document(text="変更後の本文")),
        )
        revision_summary = compare_source_manifests(
            previous=baseline,
            current=_manifest(_document(revision="revision-2")),
        )
        acl_summary = compare_source_manifests(
            previous=baseline,
            current=_manifest(_document(acl_hash="acl-2")),
        )
        config_summary = compare_source_manifests(
            previous=baseline,
            current=_manifest(
                _document(),
                config={
                    "chunking": {"size": 512, "overlap": 64},
                    "embedding": {
                        "provider": "local",
                        "model": "test-model",
                        "dimensions": 3,
                    },
                },
            ),
        )

        self.assertEqual(content_summary.updated, 1)
        self.assertEqual(revision_summary.updated, 1)
        self.assertEqual(acl_summary.permission_changed, 1)
        self.assertEqual(acl_summary.updated, 0)
        self.assertTrue(config_summary.config_changed)
        self.assertEqual(config_summary.unchanged, 1)
        self.assertTrue(config_summary.has_changes)

    def test_deletion_tombstone_does_not_retain_text_and_expires(self) -> None:
        secret_text = "削除済みの秘密本文"
        previous = _manifest(_document(text=secret_text))
        current = _manifest()
        detected_at = datetime(2026, 8, 3, 12, 0, tzinfo=_UTC)

        with_tombstone = retain_source_tombstones(
            previous=previous,
            current=current,
            retention_days=2,
            now=detected_at,
        )

        self.assertEqual(with_tombstone.fingerprint, current.fingerprint)
        self.assertEqual(len(with_tombstone.tombstones), 1)
        serialized = json.dumps(with_tombstone.as_payload(), ensure_ascii=False)
        self.assertNotIn(secret_text, serialized)
        tombstone_payload = with_tombstone.tombstones[0].as_payload()
        self.assertNotIn("text", tombstone_payload)
        self.assertNotIn("content_hash", tombstone_payload)

        still_retained = retain_source_tombstones(
            previous=with_tombstone,
            current=current,
            retention_days=2,
            now=detected_at + timedelta(days=1),
        )
        expired = retain_source_tombstones(
            previous=with_tombstone,
            current=current,
            retention_days=2,
            now=detected_at + timedelta(days=2),
        )
        self.assertEqual(len(still_retained.tombstones), 1)
        self.assertEqual(expired.tombstones, ())

    def test_reappearing_source_removes_its_tombstone(self) -> None:
        source = _document()
        detected_at = datetime(2026, 8, 3, 12, 0, tzinfo=_UTC)
        deleted = retain_source_tombstones(
            previous=_manifest(source),
            current=_manifest(),
            retention_days=30,
            now=detected_at,
        )

        restored = retain_source_tombstones(
            previous=deleted,
            current=_manifest(source),
            retention_days=30,
            now=detected_at + timedelta(days=1),
        )

        self.assertEqual(restored.tombstones, ())
        self.assertEqual([item.document_id for item in restored.items], [source.id])

    def test_compare_reports_deleted_source_without_requiring_tombstone(self) -> None:
        previous = _manifest(_document("doc-a"), _document("doc-b"))
        current = _manifest(_document("doc-b"))

        summary = compare_source_manifests(previous=previous, current=current)

        self.assertEqual(summary.deleted, 1)
        self.assertEqual(summary.unchanged, 1)
        self.assertTrue(summary.has_changes)

    def test_manifest_round_trip_rejects_corrupt_item_checksum(self) -> None:
        manifest = _manifest(_document())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source_manifest.json"
            manifest.write(path)
            loaded = load_source_manifest(path)
            self.assertEqual(loaded.fingerprint, manifest.fingerprint)

            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["items"][0]["content_hash"] = "tampered"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "checksum"):
                load_source_manifest(path)

    def test_manifest_rejects_corrupt_fingerprint_schema_and_json(self) -> None:
        manifest = _manifest(_document())
        payload = manifest.as_payload()

        corrupt_fingerprint = dict(payload)
        corrupt_fingerprint["fingerprint"] = "tampered"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            SourceStateManifest.from_payload(corrupt_fingerprint)

        corrupt_schema = dict(payload)
        corrupt_schema["schema_version"] = SOURCE_MANIFEST_SCHEMA_VERSION + 1
        with self.assertRaisesRegex(ValueError, "schema"):
            SourceStateManifest.from_payload(corrupt_schema)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source_manifest.json"
            path.write_text("{not-json}\n", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                load_source_manifest(path)


if __name__ == "__main__":
    unittest.main()
