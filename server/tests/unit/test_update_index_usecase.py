from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from kumc_agent.domain.models.document import Document
from kumc_agent.features.indexing.change_detection import (
    SourceTombstone,
    SourceStateManifest,
    build_source_manifest,
)
from kumc_agent.features.indexing.paths import IndexSnapshot, IndexSnapshotResolver
from kumc_agent.features.indexing.service import (
    IndexBuildResult,
    PreparedSourceState,
)
from kumc_agent.features.indexing.snapshot import (
    SnapshotPublishResult,
    SnapshotValidationResult,
)
from kumc_agent.usecases.indexing.build import BuildIndexRequest, BuildIndexUsecase
from kumc_agent.usecases.indexing.update import (
    UpdateIndexRequest,
    UpdateIndexUsecase,
)


_CONFIG = {
    "chunking": {"size": 384, "overlap": 64},
    "embedding": {
        "provider": "local",
        "model": "test-model",
        "dimensions": 2,
    },
}


def _document(
    *,
    text: str = "同じ本文",
    acl_hash: str = "acl-v1",
) -> Document:
    return Document(
        id="doc-1",
        text=text,
        source_type="docs",
        source_name="docs/example.md",
        metadata={
            "source_revision": "revision-v1",
            "access_scope": {
                "visibility": "allowed_guilds",
                "source_acl_hash": acl_hash,
            },
        },
    )


def _source_manifest(
    documents: tuple[Document, ...],
    *,
    config: object = _CONFIG,
) -> SourceStateManifest:
    return build_source_manifest(documents=documents, config_payload=config)


def _new_resolver(root: Path) -> IndexSnapshotResolver:
    return IndexSnapshotResolver(
        index_root=root / "data" / "index",
        legacy_chunks_path=root / "data" / "chunks" / "chunks.jsonl",
        legacy_documents_path=root / "data" / "raw" / "documents.jsonl",
    )


def _write_current_snapshot(
    resolver: IndexSnapshotResolver,
    *,
    source_manifest: SourceStateManifest | None,
    corrupt_source_manifest: bool = False,
    snapshot_id: str = "current-snapshot",
) -> IndexSnapshot:
    release = resolver.releases_root / snapshot_id
    (release / "index").mkdir(parents=True)
    (release / "chunks").mkdir(parents=True)
    (release / "documents.jsonl").write_text("", encoding="utf-8")
    (release / "chunks" / "chunks.jsonl").write_text("", encoding="utf-8")
    if corrupt_source_manifest:
        (release / "source_manifest.json").write_text(
            "{not-json}\n",
            encoding="utf-8",
        )
    elif source_manifest is not None:
        source_manifest.write(release / "source_manifest.json")

    snapshot_manifest = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "layout": {
            "version": 1,
            "index_dir": "index",
            "chunks_dir": "chunks",
            "chunks_path": "chunks/chunks.jsonl",
            "documents_path": "documents.jsonl",
        },
        "build": {"documents": 1, "chunks": 1},
        "artifacts": [],
    }
    manifest_path = release / "manifest.json"
    manifest_path.write_text(json.dumps(snapshot_manifest), encoding="utf-8")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    resolver.current_pointer.parent.mkdir(parents=True, exist_ok=True)
    resolver.current_pointer.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "snapshot_id": snapshot_id,
                "release_path": f"releases/{snapshot_id}",
                "manifest_sha256": manifest_hash,
                "previous_snapshot_id": "previous-snapshot",
            }
        ),
        encoding="utf-8",
    )
    snapshot = resolver.resolve_pointer(resolver.current_pointer)
    if snapshot is None:
        raise AssertionError("Test snapshot was not resolved")
    return snapshot


def _write_legacy_pointer(resolver: IndexSnapshotResolver) -> None:
    resolver.current_pointer.parent.mkdir(parents=True, exist_ok=True)
    resolver.current_pointer.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "snapshot_id": "legacy-live",
                "legacy": True,
            }
        ),
        encoding="utf-8",
    )


class _Lease:
    def __init__(self) -> None:
        self.assert_owned_calls = 0

    def __enter__(self) -> _Lease:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        _ = exc_type, exc, traceback

    def assert_owned(self) -> None:
        self.assert_owned_calls += 1


class _StrictGenerationManager:
    def __init__(
        self,
        *,
        resolver: IndexSnapshotResolver,
        reject_current_validation: bool = False,
    ) -> None:
        self.resolver = resolver
        self.reject_current_validation = reject_current_validation
        self.prepare_staging_calls = 0
        self.write_manifest_calls = 0
        self.validate_calls = 0
        self.publish_calls = 0
        self.discard_staging_calls = 0
        self.lease_calls = 0
        self.validated_paths: list[Path] = []
        self.prepare_staging_seed_current: list[bool] = []

    def new_run_id(self, prefix: str = "index") -> str:
        return f"{prefix}-candidate"

    def lease(self, *, run_id: str) -> _Lease:
        self.lease_calls += 1
        if run_id != "index-candidate":
            raise AssertionError(f"Unexpected run ID: {run_id}")
        return _Lease()

    def prepare_staging(self, *, run_id: str, seed_current: bool) -> Path:
        self.prepare_staging_calls += 1
        self.prepare_staging_seed_current.append(seed_current)
        path = self.resolver.staging_root / run_id
        (path / "index").mkdir(parents=True)
        (path / "chunks").mkdir(parents=True)
        return path

    def write_manifest(
        self,
        *,
        run_id: str,
        staging_dir: Path,
        build_metadata: dict[str, object],
    ) -> Path:
        _ = run_id, build_metadata
        self.write_manifest_calls += 1
        path = staging_dir / "manifest.json"
        path.write_text("{}", encoding="utf-8")
        return path

    def validate(self, *, staging_dir: Path) -> SnapshotValidationResult:
        self.validate_calls += 1
        self.validated_paths.append(staging_dir)
        if (
            self.reject_current_validation
            and staging_dir.parent.resolve()
            == self.resolver.releases_root.resolve()
        ):
            raise ValueError("current snapshot is corrupt")
        return SnapshotValidationResult(
            artifact_count=0,
            document_count=1,
            chunk_count=1,
            dense_vector_count=1,
            dense_smoke_result_id="chunk-1",
            sparse_smoke_result_id="chunk-1",
        )

    def publish(self, *, run_id: str, staging_dir: Path) -> SnapshotPublishResult:
        _ = staging_dir
        self.publish_calls += 1
        snapshot = IndexSnapshot(
            snapshot_id=run_id,
            release_dir=self.resolver.releases_root / run_id,
            index_dir=self.resolver.releases_root / run_id / "index",
            chunks_dir=self.resolver.releases_root / run_id / "chunks",
            chunks_path=(
                self.resolver.releases_root / run_id / "chunks" / "chunks.jsonl"
            ),
            documents_path=self.resolver.releases_root / run_id / "documents.jsonl",
            manifest_path=self.resolver.releases_root / run_id / "manifest.json",
            manifest_sha256="test-manifest-hash",
        )
        return SnapshotPublishResult(
            snapshot=snapshot,
            previous_snapshot_id="current-snapshot",
            current_pointer=self.resolver.current_pointer,
            previous_pointer=self.resolver.previous_pointer,
        )

    def discard_staging(self, staging_dir: Path) -> None:
        _ = staging_dir
        self.discard_staging_calls += 1


class _StrictIndexingService:
    def __init__(
        self,
        *,
        prepared: PreparedSourceState,
        observed_after_build: PreparedSourceState | None = None,
        observed_rechecks: tuple[PreparedSourceState, ...] = tuple(),
    ) -> None:
        self.prepared = prepared
        self.observed_after_build = observed_after_build
        self.observed_rechecks = observed_rechecks
        self.prepare_build_calls = 0
        self.prepare_source_state_calls = 0
        self.build_calls: list[dict[str, object]] = []
        self.assert_unchanged_calls = 0
        self.prepare_build_refresh_sources: list[bool] = []
        self._runtime = SimpleNamespace(
            indexing=SimpleNamespace(
                incremental=SimpleNamespace(tombstone_retention_days=90)
            )
        )

    def prepare_build(
        self,
        *,
        full_rebuild: bool,
        refresh_sources: bool = True,
    ) -> None:
        self.prepare_build_calls += 1
        self.prepare_build_refresh_sources.append(refresh_sources)
        if full_rebuild:
            raise AssertionError("Update unexpectedly requested a full rebuild")

    def prepare_source_state(
        self,
        *,
        stage_selection: tuple[str, ...] | None,
    ) -> PreparedSourceState:
        self.prepare_source_state_calls += 1
        if stage_selection is not None:
            raise AssertionError("Update unexpectedly selected partial stages")
        return self.prepared

    def build_from_prepared_sources(self, **kwargs) -> IndexBuildResult:
        self.build_calls.append(dict(kwargs))
        if kwargs.get("full_rebuild") is not False:
            raise AssertionError("Update build must not be a full rebuild")
        if kwargs.get("stage_selection") is not None:
            raise AssertionError("Update build must not select stages")
        if kwargs.get("rebuild_derived") is not True:
            raise AssertionError("Changed update must rebuild derived artifacts")
        prepared = kwargs.get("prepared_source_state")
        if not isinstance(prepared, PreparedSourceState):
            raise AssertionError("Prepared source state was not forwarded")
        artifact_root = Path(kwargs["artifact_root"])
        return IndexBuildResult(
            loaded_sources=int(kwargs.get("loaded_sources") or 0),
            documents=len(prepared.documents),
            chunks=len(prepared.documents),
            index_dir=artifact_root / "index",
            source_manifest_hash=prepared.manifest.fingerprint,
            embedding={"status": "built"},
            metadata={"strict_fake": True},
        )

    def assert_source_state_unchanged(
        self,
        *,
        expected: PreparedSourceState,
        stage_selection: tuple[str, ...] | None,
    ) -> None:
        self.assert_unchanged_calls += 1
        if stage_selection is not None:
            raise AssertionError("Update unexpectedly selected stages during recheck")
        if self.observed_rechecks:
            observed = self.observed_rechecks[
                min(
                    self.assert_unchanged_calls - 1,
                    len(self.observed_rechecks) - 1,
                )
            ]
        else:
            observed = self.observed_after_build or expected
        if observed.manifest.fingerprint != expected.manifest.fingerprint:
            raise RuntimeError("Raw source data changed while the index was being built")

    @staticmethod
    def embedding_cache_compaction_enabled() -> bool:
        return False


class _DiscordPendingMarker:
    def __init__(self, *, allows_skip: bool) -> None:
        self.allows_skip = allows_skip
        self.mark_calls: list[dict[str, object]] = []

    @staticmethod
    def current_sync_id() -> str:
        return "discord-sync-1"

    def mark_index_published(self, **kwargs) -> bool:
        self.mark_calls.append(dict(kwargs))
        return self.allows_skip


class _RejectingBuildUsecase:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def execute_incremental(self, request) -> IndexBuildResult:
        self.calls.append(request)
        raise AssertionError("Rejected update reached the build usecase")


class _PartialIndexingService:
    def __init__(self, *, prepared: PreparedSourceState) -> None:
        self.prepared = prepared
        self.prepare_build_calls = 0
        self.prepare_source_state_calls = 0

    def prepare_build(
        self,
        *,
        full_rebuild: bool,
        refresh_sources: bool,
    ) -> None:
        if full_rebuild:
            raise AssertionError("Partial build unexpectedly requested full rebuild")
        if not refresh_sources:
            raise AssertionError("Partial build unexpectedly disabled refresh")
        self.prepare_build_calls += 1

    def prepare_source_state(
        self,
        *,
        stage_selection: tuple[str, ...] | None,
    ) -> PreparedSourceState:
        if stage_selection != ("summary",):
            raise AssertionError(f"Unexpected stage selection: {stage_selection}")
        self.prepare_source_state_calls += 1
        return self.prepared


def _subject(
    *,
    service: _StrictIndexingService,
    manager: _StrictGenerationManager,
    discord_loader: _DiscordPendingMarker | None = None,
) -> UpdateIndexUsecase:
    build = _build_subject(
        service=service,
        manager=manager,
        discord_loader=discord_loader,
    )
    return UpdateIndexUsecase(
        build_usecase=build,
        indexing_service=service,  # type: ignore[arg-type]
    )


def _build_subject(
    *,
    service: object,
    manager: _StrictGenerationManager,
    discord_loader: _DiscordPendingMarker | None = None,
) -> BuildIndexUsecase:
    return BuildIndexUsecase(
        indexing_service=service,  # type: ignore[arg-type]
        drive_loader=None,
        discord_loader=discord_loader,  # type: ignore[arg-type]
        hatenablog_loader=None,
        crafters_colony_loader=None,
        x_loader=None,
        generation_manager=manager,  # type: ignore[arg-type]
    )


class UpdateIndexUsecaseTests(unittest.TestCase):
    def test_unknown_partial_stage_is_rejected_before_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            document = _document()
            service = _PartialIndexingService(
                prepared=PreparedSourceState(
                    documents=(document,),
                    manifest=_source_manifest((document,)),
                )
            )
            manager = _StrictGenerationManager(resolver=resolver)

            with self.assertRaisesRegex(ValueError, "Unknown index stage"):
                _build_subject(service=service, manager=manager).execute(
                    BuildIndexRequest(stage_selection=("typo",))
                )

            self.assertEqual(manager.lease_calls, 0)
            self.assertEqual(service.prepare_build_calls, 0)

    def test_full_rebuild_with_stage_is_rejected_before_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            document = _document()
            service = _PartialIndexingService(
                prepared=PreparedSourceState(
                    documents=(document,),
                    manifest=_source_manifest((document,)),
                )
            )
            manager = _StrictGenerationManager(resolver=resolver)

            with self.assertRaisesRegex(ValueError, "without --stage"):
                _build_subject(service=service, manager=manager).execute(
                    BuildIndexRequest(
                        refresh_sources=True,
                        full_rebuild=True,
                        stage_selection=("summary",),
                    )
                )

            self.assertEqual(manager.lease_calls, 0)
            self.assertEqual(service.prepare_build_calls, 0)

    def test_partial_stage_requires_valid_base_before_source_side_effects(self) -> None:
        for case in ("missing_manifest", "corrupt_snapshot"):
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    resolver = _new_resolver(Path(tmp))
                    document = _document()
                    _write_current_snapshot(
                        resolver,
                        source_manifest=(
                            None
                            if case == "missing_manifest"
                            else _source_manifest((document,))
                        ),
                    )
                    prepared = PreparedSourceState(
                        documents=(document,),
                        manifest=_source_manifest((document,)),
                    )
                    service = _PartialIndexingService(prepared=prepared)
                    manager = _StrictGenerationManager(
                        resolver=resolver,
                        reject_current_validation=(case == "corrupt_snapshot"),
                    )

                    with self.assertRaisesRegex(
                        ValueError,
                        "valid current",
                    ):
                        _build_subject(service=service, manager=manager).execute(
                            BuildIndexRequest(
                                refresh_sources=True,
                                stage_selection=("summary",),
                            )
                        )

                    self.assertEqual(service.prepare_build_calls, 0)
                    self.assertEqual(service.prepare_source_state_calls, 0)
                    self.assertEqual(manager.prepare_staging_calls, 0)
                    self.assertEqual(manager.publish_calls, 0)

    def test_partial_stage_rejects_source_content_acl_and_deletion_changes(self) -> None:
        cases = {
            "content": (_document(text="changed"),),
            "acl": (_document(acl_hash="acl-v2"),),
            "deletion": tuple(),
        }
        for case, documents in cases.items():
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    resolver = _new_resolver(Path(tmp))
                    baseline = _document()
                    _write_current_snapshot(
                        resolver,
                        source_manifest=_source_manifest((baseline,)),
                    )
                    prepared = PreparedSourceState(
                        documents=documents,
                        manifest=_source_manifest(documents),
                    )
                    service = _PartialIndexingService(prepared=prepared)
                    manager = _StrictGenerationManager(resolver=resolver)

                    with self.assertRaisesRegex(
                        ValueError,
                        "cannot publish after source",
                    ):
                        _build_subject(service=service, manager=manager).execute(
                            BuildIndexRequest(
                                refresh_sources=True,
                                stage_selection=("summary",),
                            )
                        )

                    self.assertEqual(service.prepare_build_calls, 1)
                    self.assertEqual(service.prepare_source_state_calls, 1)
                    self.assertEqual(manager.prepare_staging_calls, 0)
                    self.assertEqual(manager.publish_calls, 0)

    def test_partial_stage_rejects_index_configuration_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            document = _document()
            _write_current_snapshot(
                resolver,
                source_manifest=_source_manifest((document,)),
            )
            changed_config = {
                **_CONFIG,
                "chunking": {"size": 512, "overlap": 64},
            }
            service = _PartialIndexingService(
                prepared=PreparedSourceState(
                    documents=(document,),
                    manifest=_source_manifest(
                        (document,),
                        config=changed_config,
                    ),
                )
            )
            manager = _StrictGenerationManager(resolver=resolver)

            with self.assertRaisesRegex(ValueError, "configuration"):
                _build_subject(service=service, manager=manager).execute(
                    BuildIndexRequest(stage_selection=("summary",))
                )

            self.assertEqual(manager.prepare_staging_calls, 0)
            self.assertEqual(manager.publish_calls, 0)

    def test_rejects_full_rebuild_and_stage_selection_before_build_call(self) -> None:
        build = _RejectingBuildUsecase()
        subject = UpdateIndexUsecase(
            build_usecase=build,  # type: ignore[arg-type]
            indexing_service=object(),  # type: ignore[arg-type]
        )

        for request, expected in (
            (UpdateIndexRequest(full_rebuild=True), "full rebuild"),
            (
                UpdateIndexRequest(stage_selection=("summary",)),
                "partial stages",
            ),
        ):
            with self.subTest(request=request):
                with self.assertRaisesRegex(ValueError, expected):
                    subject.execute(request)

        self.assertEqual(build.calls, [])

    def test_unchanged_fingerprint_skips_staging_build_and_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resolver = _new_resolver(root)
            previous = _source_manifest((_document(),))
            current_snapshot = _write_current_snapshot(
                resolver,
                source_manifest=previous,
            )
            prepared = PreparedSourceState(
                documents=(_document(),),
                manifest=_source_manifest((_document(),)),
            )
            service = _StrictIndexingService(prepared=prepared)
            manager = _StrictGenerationManager(resolver=resolver)

            result = _subject(service=service, manager=manager).execute(
                UpdateIndexRequest(refresh_sources=False)
            )

            self.assertEqual(result.status, "skipped")
            self.assertFalse(result.published)
            self.assertEqual(result.snapshot_id, current_snapshot.snapshot_id)
            self.assertEqual(result.index_dir, current_snapshot.index_dir)
            self.assertEqual(manager.prepare_staging_calls, 0)
            self.assertEqual(manager.publish_calls, 0)
            self.assertEqual(service.build_calls, [])
            self.assertEqual(service.prepare_build_refresh_sources, [False])

    def test_corrupt_current_snapshot_disables_no_change_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            document = _document()
            _write_current_snapshot(
                resolver,
                source_manifest=_source_manifest((document,)),
            )
            prepared = PreparedSourceState(
                documents=(document,),
                manifest=_source_manifest((document,)),
            )
            service = _StrictIndexingService(prepared=prepared)
            manager = _StrictGenerationManager(
                resolver=resolver,
                reject_current_validation=True,
            )
            discord = _DiscordPendingMarker(allows_skip=True)

            result = _subject(
                service=service,
                manager=manager,
                discord_loader=discord,
            ).execute(UpdateIndexRequest(refresh_sources=False))

            self.assertEqual(result.status, "published")
            self.assertTrue(result.published)
            self.assertEqual(len(service.build_calls), 1)
            self.assertEqual(manager.publish_calls, 1)
            self.assertEqual(manager.validate_calls, 2)
            self.assertEqual(discord.mark_calls, [])
            self.assertEqual(manager.prepare_staging_seed_current, [False])

    def test_content_acl_config_and_deletion_changes_publish_new_snapshot(self) -> None:
        changed_config = {
            **_CONFIG,
            "chunking": {"size": 512, "overlap": 64},
        }
        cases = {
            "content": ((_document(text="変更後の本文"),), _CONFIG),
            "acl": ((_document(acl_hash="acl-v2"),), _CONFIG),
            "config": ((_document(),), changed_config),
            "deletion": (tuple(), _CONFIG),
        }
        for case, (documents, config) in cases.items():
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    resolver = _new_resolver(Path(tmp))
                    previous = _source_manifest((_document(),))
                    current_snapshot = _write_current_snapshot(
                        resolver,
                        source_manifest=previous,
                    )
                    prepared = PreparedSourceState(
                        documents=documents,
                        manifest=_source_manifest(documents, config=config),
                    )
                    service = _StrictIndexingService(prepared=prepared)
                    manager = _StrictGenerationManager(resolver=resolver)

                    result = _subject(service=service, manager=manager).execute(
                        UpdateIndexRequest(refresh_sources=False)
                    )

                    self.assertEqual(result.status, "published")
                    self.assertTrue(result.published)
                    self.assertNotEqual(result.snapshot_id, current_snapshot.snapshot_id)
                    self.assertEqual(result.snapshot_id, "index-candidate")
                    self.assertEqual(manager.prepare_staging_calls, 1)
                    self.assertEqual(
                        manager.prepare_staging_seed_current,
                        [False],
                    )
                    self.assertEqual(manager.publish_calls, 1)
                    self.assertEqual(len(service.build_calls), 1)

    def test_missing_corrupt_source_manifest_and_legacy_snapshot_rebuild(self) -> None:
        for case in ("missing", "corrupt", "legacy"):
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as tmp:
                    resolver = _new_resolver(Path(tmp))
                    if case == "legacy":
                        _write_legacy_pointer(resolver)
                    else:
                        _write_current_snapshot(
                            resolver,
                            source_manifest=None,
                            corrupt_source_manifest=case == "corrupt",
                        )
                    document = _document()
                    prepared = PreparedSourceState(
                        documents=(document,),
                        manifest=_source_manifest((document,)),
                    )
                    service = _StrictIndexingService(prepared=prepared)
                    manager = _StrictGenerationManager(resolver=resolver)

                    result = _subject(service=service, manager=manager).execute(
                        UpdateIndexRequest(refresh_sources=False)
                    )

                    self.assertEqual(result.status, "published")
                    self.assertTrue(result.published)
                    self.assertEqual(manager.publish_calls, 1)
                    self.assertEqual(len(service.build_calls), 1)

    def test_source_change_during_build_rejects_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            _write_current_snapshot(
                resolver,
                source_manifest=_source_manifest((_document(),)),
            )
            prepared = PreparedSourceState(
                documents=(_document(text="build input"),),
                manifest=_source_manifest((_document(text="build input"),)),
            )
            changed_during_build = PreparedSourceState(
                documents=(_document(text="changed during build"),),
                manifest=_source_manifest(
                    (_document(text="changed during build"),)
                ),
            )
            service = _StrictIndexingService(
                prepared=prepared,
                observed_after_build=changed_during_build,
            )
            manager = _StrictGenerationManager(resolver=resolver)

            with self.assertRaisesRegex(RuntimeError, "changed while"):
                _subject(service=service, manager=manager).execute(
                    UpdateIndexRequest(refresh_sources=False)
                )

            self.assertEqual(len(service.build_calls), 1)
            self.assertEqual(service.assert_unchanged_calls, 1)
            self.assertEqual(manager.write_manifest_calls, 0)
            self.assertEqual(manager.publish_calls, 0)
            self.assertEqual(manager.discard_staging_calls, 1)

    def test_source_change_after_validation_rejects_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            _write_current_snapshot(
                resolver,
                source_manifest=_source_manifest((_document(),)),
            )
            prepared = PreparedSourceState(
                documents=(_document(text="build input"),),
                manifest=_source_manifest((_document(text="build input"),)),
            )
            changed_before_publish = PreparedSourceState(
                documents=(_document(text="changed before publish"),),
                manifest=_source_manifest(
                    (_document(text="changed before publish"),)
                ),
            )
            service = _StrictIndexingService(
                prepared=prepared,
                observed_rechecks=(prepared, changed_before_publish),
            )
            manager = _StrictGenerationManager(resolver=resolver)

            with self.assertRaisesRegex(RuntimeError, "changed while"):
                _subject(service=service, manager=manager).execute(
                    UpdateIndexRequest(refresh_sources=False)
                )

            self.assertEqual(service.assert_unchanged_calls, 2)
            self.assertEqual(manager.validate_calls, 1)
            self.assertEqual(manager.publish_calls, 0)
            self.assertEqual(manager.discard_staging_calls, 1)

    def test_expired_tombstone_forces_snapshot_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            document = _document()
            previous = replace(
                _source_manifest((document,)),
                tombstones=(
                    SourceTombstone(
                        document_id="deleted-doc",
                        source_type="docs",
                        previous_state_hash="deleted-state",
                        reason="deleted_or_permission_lost",
                        detected_at="2020-01-01T00:00:00+00:00",
                        expires_at="2020-01-02T00:00:00+00:00",
                    ),
                ),
            )
            _write_current_snapshot(
                resolver,
                source_manifest=previous,
            )
            prepared = PreparedSourceState(
                documents=(document,),
                manifest=_source_manifest((document,)),
            )
            service = _StrictIndexingService(prepared=prepared)
            manager = _StrictGenerationManager(resolver=resolver)

            result = _subject(service=service, manager=manager).execute(
                UpdateIndexRequest(refresh_sources=False)
            )

            self.assertEqual(result.status, "published")
            self.assertTrue(result.published)
            self.assertEqual(manager.publish_calls, 1)
            self.assertTrue(result.change_summary["tombstones_changed"])
            forwarded = service.build_calls[0]["prepared_source_state"]
            self.assertIsInstance(forwarded, PreparedSourceState)
            self.assertEqual(forwarded.manifest.tombstones, ())

    def test_discord_pending_marker_prevents_no_change_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _new_resolver(Path(tmp))
            document = _document()
            _write_current_snapshot(
                resolver,
                source_manifest=_source_manifest((document,)),
            )
            prepared = PreparedSourceState(
                documents=(document,),
                manifest=_source_manifest((document,)),
            )
            service = _StrictIndexingService(prepared=prepared)
            manager = _StrictGenerationManager(resolver=resolver)
            discord = _DiscordPendingMarker(allows_skip=False)

            result = _subject(
                service=service,
                manager=manager,
                discord_loader=discord,
            ).execute(UpdateIndexRequest(refresh_sources=False))

            self.assertEqual(result.status, "published")
            self.assertTrue(result.published)
            self.assertEqual(len(service.build_calls), 1)
            self.assertEqual(manager.publish_calls, 1)
            self.assertEqual(len(discord.mark_calls), 1)
            self.assertEqual(discord.mark_calls[0]["snapshot_id"], "current-snapshot")
            self.assertEqual(discord.mark_calls[0]["sync_id"], "discord-sync-1")


if __name__ == "__main__":
    unittest.main()
