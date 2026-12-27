from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.document import Document
from kumc_agent.features.indexing.service import (
    IndexingService,
    _DocumentIdentityLookup,
)
from kumc_agent.features.rag.components.retrieval import RetrievalComponent
from kumc_agent.infra.indexing.chunks import load_chunks_from_dir
from kumc_agent.utils.hashing import stable_hash


class IndexingDocumentIdentityTests(unittest.TestCase):
    def test_legacy_identity_lookup_covers_supported_source_types(self) -> None:
        documents = [
            Document(
                id="drive-doc",
                text="drive",
                source_type="docs",
                source_name="docs/folder/drive.md",
                metadata={
                    "drive_file_id": "drive-file-1",
                    "path": "docs/folder/drive.md",
                },
            ),
            Document(
                id="plain-doc",
                text="plain",
                source_type="docs",
                source_name="docs/nested/guide.md",
                metadata={"path": "docs/nested/guide.md"},
            ),
            Document(
                id="discord-doc",
                text="discord",
                source_type="discord_message",
                source_name="messages/guild-1/channel-1.jsonl",
                metadata={"guild_id": "guild-1", "channel_id": "channel-1"},
            ),
            Document(
                id="x-doc",
                text="x",
                source_type="x_posts",
                source_name="x/posts.jsonl",
                metadata={"x_author_handle": "@kumc"},
            ),
            Document(
                id="hatena-doc",
                text="hatena",
                source_type="hatenablog",
                source_name="hatenablog/entry.md",
                metadata={"hatenablog_url": "https://example.com/entry"},
            ),
            Document(
                id="crafters-doc",
                text="crafters",
                source_type="crafters_colony",
                source_name="crafters_colony/article.md",
                metadata={
                    "crafters_colony_article_url": "https://example.com/article"
                },
            ),
        ]
        cases = (
            (
                "drive-doc",
                {
                    "source_type": "docs",
                    "drive_file_id": "drive-file-1",
                    "source_file_name": "folder/drive.md",
                },
            ),
            (
                "plain-doc",
                {
                    "source_type": "docs",
                    "source_file_name": "nested/guide.md",
                },
            ),
            (
                "discord-doc",
                {
                    "source_type": "messages",
                    "guild_id": "guild-1",
                    "channel_id": "channel-1",
                },
            ),
            (
                "x-doc",
                {
                    "source_type": "x_posts",
                    "x_author_handle": "@KUMC",
                },
            ),
            (
                "hatena-doc",
                {
                    "source_type": "hatenablog",
                    "hatenablog_url": "https://example.com/entry",
                },
            ),
            (
                "crafters-doc",
                {
                    "source_type": "crafters_colony",
                    "crafters_colony_article_url": "https://example.com/article",
                },
            ),
        )
        lookup = _DocumentIdentityLookup.from_documents(documents)
        service = IndexingService.__new__(IndexingService)

        for expected_document_id, metadata in cases:
            with self.subTest(document_id=expected_document_id):
                converted = service._legacy_chunk_to_domain_chunk(  # noqa: SLF001
                    legacy_chunk=SimpleNamespace(
                        text="legacy chunk",
                        metadata={
                            **metadata,
                            "chunk_id": 0,
                            "chunk_stage": "first_recursive",
                        },
                    ),
                    fallback_index=0,
                    document_lookup=lookup,
                )
                self.assertIsNotNone(converted)
                assert converted is not None
                self.assertEqual(converted.document_id, expected_document_id)
                self.assertEqual(
                    converted.metadata["document_id"],
                    expected_document_id,
                )

    def test_lookup_rejects_conflicting_and_ambiguous_legacy_keys(self) -> None:
        documents = [
            Document(
                id="doc-a",
                text="a",
                source_type="docs",
                source_name="docs/a/report.md",
                metadata={"drive_file_id": "drive-a"},
            ),
            Document(
                id="doc-b",
                text="b",
                source_type="docs",
                source_name="docs/b/report.md",
            ),
        ]
        lookup = _DocumentIdentityLookup.from_documents(documents)

        with self.assertRaisesRegex(ValueError, "keys conflict"):
            lookup.resolve(
                {
                    "source_type": "docs",
                    "drive_file_id": "drive-a",
                    "source_file_name": "b/report.md",
                }
            )
        with self.assertRaisesRegex(ValueError, "keys conflict"):
            lookup.resolve(
                {
                    "document_id": "doc-a",
                    "source_type": "docs",
                    "source_file_name": "b/report.md",
                }
            )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            lookup.resolve(
                {
                    "source_type": "docs",
                    "source_file_name": "report.md",
                }
            )
        with self.assertRaisesRegex(ValueError, "cannot be matched"):
            lookup.resolve(
                {
                    "source_type": "docs",
                    "source_file_name": "missing.md",
                }
            )
        with self.assertRaisesRegex(ValueError, "unknown canonical"):
            lookup.resolve(
                {
                    "document_id": "deleted-document",
                    "source_type": "docs",
                    "drive_file_id": "drive-a",
                }
            )

    def test_unique_drive_id_allows_a_path_shared_by_multiple_documents(self) -> None:
        documents = [
            Document(
                id="sheet-a",
                text="same sheet",
                source_type="sheets",
                source_name="sheets/drive-a__sheet.csv",
                metadata={
                    "drive_file_id": "drive-a",
                    "drive_path": "archive/shared sheet",
                },
            ),
            Document(
                id="sheet-b",
                text="same sheet",
                source_type="sheets",
                source_name="sheets/drive-b__sheet.csv",
                metadata={
                    "drive_file_id": "drive-b",
                    "drive_path": "archive/shared sheet",
                },
            ),
        ]
        lookup = _DocumentIdentityLookup.from_documents(documents)

        self.assertEqual(
            lookup.resolve(
                {
                    "source_type": "sheets",
                    "drive_file_id": "drive-a",
                    "drive_file_path": "archive/shared sheet",
                    "source_file_name": "drive-a__sheet.csv",
                }
            ),
            "sheet-a",
        )
        self.assertEqual(
            lookup.resolve(
                {
                    "document_id": "sheet-b",
                    "source_type": "sheets",
                    "drive_file_id": "drive-b",
                    "drive_file_path": "archive/shared sheet",
                    "source_file_name": "drive-b__sheet.csv",
                }
            ),
            "sheet-b",
        )

    def test_recursive_chunking_propagates_canonical_document_id(self) -> None:
        try:
            from kumc_agent.infra.indexing.chunking import (
                recursive_chunk_dir,
                recursive_chunk_jsonl_dir,
            )
        except ModuleNotFoundError as exc:
            if exc.name == "langchain_text_splitters":
                self.skipTest("langchain_text_splitters is unavailable")
            raise
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_docs = root / "docs"
            source = raw_docs / "nested" / "guide.md"
            source.parent.mkdir(parents=True)
            source.write_text("canonical identity body", encoding="utf-8")
            first_chunks = root / "first"
            recursive_chunk_dir(
                raw_data_dir=raw_docs,
                chunk_dir=first_chunks,
                chunk_size=1000,
                chunk_overlap=0,
                separators=("\n\n", "\n", " "),
                source_type="docs",
                stage="first_recursive",
            )

            first = load_chunks_from_dir(first_chunks)
            self.assertEqual(len(first), 1)
            expected_document_id = stable_hash("docs:docs/nested/guide.md")
            self.assertEqual(first[0].metadata["document_id"], expected_document_id)
            self.assertEqual(
                first[0].metadata["source_file_name"],
                "nested/guide.md",
            )

            second_chunks = root / "second"
            recursive_chunk_jsonl_dir(
                input_chunk_dir=first_chunks,
                output_chunk_dir=second_chunks,
                chunk_size=1000,
                chunk_overlap=0,
                separators=("\n\n", "\n", " "),
                stage="second_recursive",
            )
            second = load_chunks_from_dir(second_chunks)
            self.assertEqual(second[0].metadata["document_id"], expected_document_id)

    def test_message_and_x_chunking_propagate_canonical_document_id(self) -> None:
        try:
            from kumc_agent.infra.indexing.chunking import message_chunk_jsonl_dir
        except ModuleNotFoundError as exc:
            if exc.name == "langchain_text_splitters":
                self.skipTest("langchain_text_splitters is unavailable")
            raise
        cases = (
            (
                "discord",
                "messages",
                "guild-1/channel-1.jsonl",
                {
                    "source_type": "discord_message",
                    "guild_id": "guild-1",
                    "channel_id": "channel-1",
                    "author_name": "member",
                },
                "discord_message:messages/guild-1/channel-1.jsonl",
            ),
            (
                "x",
                "x",
                "posts.jsonl",
                {
                    "source_type": "x_posts",
                    "x_author_handle": "@kumc",
                    "author_name": "kumc",
                },
                "x_posts:x/posts.jsonl",
            ),
        )
        for case_name, root_name, relative_path, metadata, identity in cases:
            with self.subTest(source=case_name):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    raw = root / root_name
                    source = raw / relative_path
                    source.parent.mkdir(parents=True)
                    source.write_text(
                        json.dumps(
                            {"text": "message body", "metadata": metadata},
                            ensure_ascii=False,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    output = root / "chunks"
                    message_chunk_jsonl_dir(
                        raw_messages_dir=raw,
                        chunk_dir=output,
                        chunk_size=1000,
                        chunk_overlap=0,
                        stage="first_recursive",
                    )

                    chunks = load_chunks_from_dir(output)
                    self.assertEqual(len(chunks), 1)
                    self.assertEqual(
                        chunks[0].metadata["document_id"],
                        stable_hash(identity),
                    )

    def test_keyword_chunk_prefers_canonical_document_id(self) -> None:
        retrieval = RetrievalComponent.__new__(RetrievalComponent)
        canonical = retrieval._keyword_doc_to_chunk(  # noqa: SLF001
            SimpleNamespace(
                page_content="keyword body",
                metadata={
                    "document_id": "prepared-document-id",
                    "source_type": "docs",
                    "source_file_name": "legacy-name.md",
                },
            )
        )
        fallback = retrieval._keyword_doc_to_chunk(  # noqa: SLF001
            SimpleNamespace(
                page_content="keyword body",
                metadata={
                    "source_type": "docs",
                    "source_file_name": "legacy-name.md",
                },
            )
        )

        self.assertEqual(canonical.document_id, "prepared-document-id")
        self.assertEqual(
            fallback.document_id,
            stable_hash("docs:legacy-name.md"),
        )


if __name__ == "__main__":
    unittest.main()
