from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.features.indexing.service import IndexingService
from kumc_agent.features.indexing.paths import IndexSnapshotResolver
from kumc_agent.features.indexing.snapshot import IndexGenerationManager
from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.usecases.indexing.build import BuildIndexRequest, BuildIndexUsecase


class _RawDocumentLoader:
    def __init__(self, *, output_path: Path) -> None:
        self._output_path = output_path

    def load(self) -> int:
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._output_path.write_text("refresh 後のデータ", encoding="utf-8")
        return 1


class BuildIndexUsecaseTests(unittest.TestCase):
    @staticmethod
    def _all_stage_runtime(*, summary_enabled: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            indexing=SimpleNamespace(
                stages=SimpleNamespace(
                    second_recursive_enabled=True,
                    sparse_second_recursive_enabled=True,
                    summary_enabled=summary_enabled,
                )
            )
        )

    def test_partial_stage_expands_enabled_downstream_dependencies(self) -> None:
        service = object.__new__(IndexingService)
        service._runtime = self._all_stage_runtime()  # type: ignore[attr-defined]

        self.assertEqual(
            service.resolve_stage_selection(("second_recursive",)),
            (
                "second_recursive",
                "sparse_second_recursive",
                "summary",
            ),
        )
        self.assertEqual(
            service.resolve_stage_selection(("summary",)),
            ("summary",),
        )

    def test_selected_stage_is_cleared_even_when_refresh_flags_are_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = object.__new__(IndexingService)
            root = Path(tmp)
            service._runtime = SimpleNamespace(  # type: ignore[attr-defined]
                indexing=SimpleNamespace(
                    refresh=SimpleNamespace(
                        clear_first_recursive_chunk_data=False,
                        clear_second_recursive_chunk_data=False,
                        clear_summary_chunk_data=False,
                    )
                )
            )
            for attribute in (
                "_first_rec_dir",
                "_second_rec_dir",
                "_sparse_second_rec_dir",
                "_summary_dir",
            ):
                path = root / attribute.removeprefix("_")
                path.mkdir()
                (path / "existing.jsonl").write_text("{}\n", encoding="utf-8")
                setattr(service, attribute, path)

            service._apply_derived_clear_flags(  # noqa: SLF001
                full_rebuild=False,
                rebuild_derived=False,
                stage_selection=("summary",),
            )

            self.assertFalse(any(service._summary_dir.iterdir()))  # type: ignore[attr-defined]
            self.assertTrue(any(service._second_rec_dir.iterdir()))  # type: ignore[attr-defined]

    def test_service_rejects_disabled_partial_stage(self) -> None:
        service = object.__new__(IndexingService)
        service._runtime = self._all_stage_runtime(  # type: ignore[attr-defined]
            summary_enabled=False
        )

        with self.assertRaisesRegex(ValueError, "disabled"):
            service.validate_stage_selection(("summary",))

    def test_service_rejects_full_rebuild_with_partial_stage_at_entry(self) -> None:
        service = object.__new__(IndexingService)

        for method_name in ("build", "build_from_prepared_sources"):
            with self.subTest(method=method_name):
                method = getattr(service, method_name)
                with self.assertRaisesRegex(ValueError, "without --stage"):
                    method(
                        loaded_sources=0,
                        full_rebuild=True,
                        stage_selection=("summary",),
                    )

    def test_prepare_full_rebuild_without_refresh_preserves_raw_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            service = object.__new__(IndexingService)
            service._runtime = SimpleNamespace(  # type: ignore[attr-defined]
                indexing=SimpleNamespace(
                    refresh=SimpleNamespace(clear_raw_data=True)
                )
            )
            service._raw_dir = raw_dir  # type: ignore[attr-defined]
            service._raw_docs_dir = raw_dir / "docs"  # type: ignore[attr-defined]
            service._raw_sheets_dir = raw_dir / "sheets"  # type: ignore[attr-defined]
            service._raw_messages_dir = raw_dir / "messages"  # type: ignore[attr-defined]
            service._raw_x_dir = raw_dir / "x"  # type: ignore[attr-defined]
            service._raw_hatenablog_dir = (  # type: ignore[attr-defined]
                raw_dir / "hatenablog"
            )
            service._raw_crafters_colony_dir = (  # type: ignore[attr-defined]
                raw_dir / "crafters_colony"
            )
            stale_path = service._raw_docs_dir / "stale.md"  # type: ignore[attr-defined]
            stale_path.parent.mkdir(parents=True)
            stale_path.write_text("keep without refresh", encoding="utf-8")
            archive_path = service._raw_x_dir / "tweets.js"  # type: ignore[attr-defined]
            generated_path = service._raw_x_dir / "posts.jsonl"  # type: ignore[attr-defined]
            generated_state_path = generated_path.with_suffix(  # type: ignore[attr-defined]
                generated_path.suffix + ".state.json"
            )
            archive_path.parent.mkdir(parents=True)
            archive_path.write_text("window.YTD.tweets.part0 = [];", encoding="utf-8")
            generated_path.write_text("{}\n", encoding="utf-8")
            generated_state_path.write_text("{}", encoding="utf-8")

            service.prepare_build(
                full_rebuild=True,
                refresh_sources=False,
            )

            self.assertTrue(stale_path.exists())
            service.prepare_build(
                full_rebuild=True,
                refresh_sources=True,
            )
            self.assertFalse(stale_path.exists())
            self.assertTrue(archive_path.exists())
            self.assertFalse(generated_path.exists())
            self.assertFalse(generated_state_path.exists())

    def test_discord_lifecycle_requires_all_enabled_dependent_stages(self) -> None:
        service = object.__new__(IndexingService)
        service._runtime = SimpleNamespace(  # type: ignore[attr-defined]
            indexing=SimpleNamespace(
                stages=SimpleNamespace(
                    second_recursive_enabled=True,
                    sparse_second_recursive_enabled=True,
                    summary_enabled=True,
                ),
                refresh=SimpleNamespace(
                    clear_first_recursive_chunk_data=False,
                    clear_second_recursive_chunk_data=False,
                    clear_summary_chunk_data=False,
                    update_first_recursive_chunk_data=True,
                    update_second_recursive_chunk_data=True,
                    update_sparse_second_recursive_chunk_data=True,
                    update_summary_chunk_data=True,
                ),
            )
        )

        self.assertTrue(
            service._discord_lifecycle_reconciliation_guaranteed(  # noqa: SLF001
                selected=set(),
                full_rebuild=False,
            )
        )
        self.assertFalse(
            service._discord_lifecycle_reconciliation_guaranteed(  # noqa: SLF001
                selected={"first_recursive", "second_recursive"},
                full_rebuild=False,
            )
        )

        service._runtime.indexing.refresh.update_summary_chunk_data = (  # type: ignore[attr-defined]
            False
        )
        self.assertFalse(
            service._discord_lifecycle_reconciliation_guaranteed(  # noqa: SLF001
                selected=set(),
                full_rebuild=False,
            )
        )
        self.assertTrue(
            service._discord_lifecycle_reconciliation_guaranteed(  # noqa: SLF001
                selected=set(),
                full_rebuild=False,
                rebuild_derived=True,
            )
        )
        self.assertTrue(
            service._discord_lifecycle_reconciliation_guaranteed(  # noqa: SLF001
                selected={
                    "first_recursive",
                    "second_recursive",
                    "sparse_second_recursive",
                    "summary",
                },
                full_rebuild=True,
            )
        )

    def test_full_rebuild_refresh_preserves_existing_raw_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            data_dir = base_dir / "data"
            raw_dir = data_dir / "raw"
            index_dir = data_dir / "index"
            stale_path = raw_dir / "docs" / "stale.md"
            refreshed_path = raw_dir / "docs" / "refreshed.md"
            stale_path.parent.mkdir(parents=True, exist_ok=True)
            stale_path.write_text("消去対象", encoding="utf-8")

            refresh_config = SimpleNamespace(
                clear_raw_data=False,
                clear_first_recursive_chunk_data=False,
                clear_second_recursive_chunk_data=False,
                clear_summary_chunk_data=False,
            )
            runtime_config = SimpleNamespace(
                app=SimpleNamespace(data_dir=data_dir, index_dir=index_dir),
                indexing=SimpleNamespace(refresh=refresh_config),
                features=SimpleNamespace(
                    retrieval=SimpleNamespace(
                        sudachi_mode="B",
                        sparse_bm25_k1=1.5,
                        sparse_bm25_b=0.75,
                        sparse_use_normalized_form=True,
                        sparse_remove_symbols=True,
                    )
                ),
            )
            storage = SimpleNamespace(
                save_documents=Mock(),
                save_chunks=Mock(),
            )
            embedder = SimpleNamespace(
                embed_documents=Mock(
                    side_effect=lambda texts: np.ones(
                        (len(texts), 3),
                        dtype=np.float32,
                    )
                )
            )
            faiss_index = SimpleNamespace(_index_dir=index_dir, build=Mock())
            bm25_index = SimpleNamespace(build=Mock())
            indexing_service = IndexingService(
                storage=storage,  # type: ignore[arg-type]
                embedder=embedder,  # type: ignore[arg-type]
                faiss_index=faiss_index,  # type: ignore[arg-type]
                bm25_index=bm25_index,  # type: ignore[arg-type]
                raw_dir=raw_dir,
                app_config=runtime_config,  # type: ignore[arg-type]
            )
            with self.assertRaisesRegex(RuntimeError, "Direct live index builds"):
                indexing_service.build(loaded_sources=0, full_rebuild=True)
            self.assertTrue(stale_path.exists())
            loader = _RawDocumentLoader(output_path=refreshed_path)
            discord_loader = SimpleNamespace(
                load=Mock(return_value=0),
                current_sync_id=Mock(return_value="discord-sync-1"),
                validate_index_artifacts=Mock(return_value=True),
                mark_index_published=Mock(),
            )
            snapshot_resolver = IndexSnapshotResolver(
                index_root=index_dir,
                legacy_chunks_path=data_dir / "chunks" / "chunks.jsonl",
                legacy_documents_path=raw_dir / "documents.jsonl",
            )
            usecase = BuildIndexUsecase(
                indexing_service=indexing_service,
                drive_loader=loader,  # type: ignore[arg-type]
                discord_loader=discord_loader,  # type: ignore[arg-type]
                hatenablog_loader=None,
                crafters_colony_loader=None,
                x_loader=None,
                generation_manager=IndexGenerationManager(
                    resolver=snapshot_resolver,
                    lock_ttl_seconds=30,
                    lock_heartbeat_seconds=1,
                    keep_releases=2,
                ),
            )

            with (
                patch.object(
                    indexing_service,
                    "_build_legacy_app_config",
                    return_value=object(),
                ),
                patch.object(indexing_service, "_ensure_legacy_prompt_env_defaults"),
                patch.object(indexing_service, "_run_legacy_chunk_pipeline"),
                patch.object(
                    indexing_service,
                    "_load_index_chunks_from_legacy_dirs",
                    side_effect=lambda **_: [
                        Chunk(
                            id=f"chunk-{document.id}",
                            document_id=document.id,
                            text=document.text,
                            index=0,
                            metadata=dict(document.metadata),
                        )
                        for document in indexing_service._parse_documents_from_raw()
                    ],
                ),
                patch.object(
                    indexing_service,
                    "_build_keyword_inverted_indexes",
                    side_effect=lambda **_: indexing_service._build_keyword_indexes_payload(
                        sparse_chunks=[],
                        second_chunks=[],
                    ),
                ),
                patch.object(
                    indexing_service,
                    "_build_material_catalog_legacy",
                    side_effect=lambda **_: indexing_service._build_material_catalog(
                        documents=indexing_service._parse_documents_from_raw()
                    ),
                ),
            ):
                result = usecase.execute(
                    BuildIndexRequest(refresh_sources=True, full_rebuild=True)
                )

            self.assertEqual(result.loaded_sources, 1)
            self.assertEqual(result.documents, 2)
            self.assertTrue(stale_path.exists())
            self.assertEqual(
                refreshed_path.read_text(encoding="utf-8"),
                "refresh 後のデータ",
            )
            self.assertTrue(result.snapshot_id)
            discord_loader.validate_index_artifacts.assert_called_once()
            validate_kwargs = (
                discord_loader.validate_index_artifacts.call_args.kwargs
            )
            self.assertEqual(validate_kwargs["sync_id"], "discord-sync-1")
            self.assertEqual(validate_kwargs["chunks_path"].name, "chunks.jsonl")
            discord_loader.mark_index_published.assert_called_once()
            mark_kwargs = discord_loader.mark_index_published.call_args.kwargs
            self.assertEqual(mark_kwargs["snapshot_id"], result.snapshot_id)
            self.assertEqual(mark_kwargs["sync_id"], "discord-sync-1")
            self.assertTrue(mark_kwargs["chunks_path"].is_file())
            self.assertTrue(mark_kwargs["chunks_dir"].is_dir())
            self.assertTrue(index_dir.joinpath("current.json").exists())
            self.assertIsNotNone(result.manifest_path)
            published_documents_path = result.manifest_path.parent / "documents.jsonl"
            published_documents = [
                json.loads(line)
                for line in published_documents_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(published_documents), 2)
            self.assertEqual(
                {row["source_name"] for row in published_documents},
                {"docs/refreshed.md", "docs/stale.md"},
            )


if __name__ == "__main__":
    unittest.main()
