from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import logging
from pathlib import Path
import threading

from kumc_agent.features.indexing.change_detection import (
    SOURCE_MANIFEST_FILE_NAME,
    SourceChangeSummary,
    SourceStateManifest,
    compare_source_manifests,
    load_source_manifest,
    retain_source_tombstones,
)
from kumc_agent.features.indexing.lock import FileIndexingLease
from kumc_agent.features.indexing.paths import IndexSnapshot
from kumc_agent.features.indexing.progress import (
    IndexProgressCallback,
    report_index_progress,
)
from kumc_agent.features.indexing.service import (
    IndexBuildResult,
    IndexingService,
    PreparedSourceState,
    validate_index_stage_names,
)
from kumc_agent.features.indexing.snapshot import IndexGenerationManager
from kumc_agent.infra.loaders.crafters_colony import CraftersColonyLoader
from kumc_agent.infra.loaders.discord import DiscordLoader
from kumc_agent.infra.loaders.google_drive import GoogleDriveLoader
from kumc_agent.infra.loaders.hatenablog import HatenaBlogLoader
from kumc_agent.infra.loaders.x import XPostsLoader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildIndexRequest:
    refresh_sources: bool = True
    full_rebuild: bool = False
    stage_selection: tuple[str, ...] | None = None
    allow_cancel: bool = False
    cancel_event: threading.Event | None = None
    progress_callback: IndexProgressCallback | None = None


class BuildIndexUsecase:
    def __init__(
        self,
        *,
        indexing_service: IndexingService,
        drive_loader: GoogleDriveLoader | None,
        discord_loader: DiscordLoader | None,
        hatenablog_loader: HatenaBlogLoader | None,
        crafters_colony_loader: CraftersColonyLoader | None,
        x_loader: XPostsLoader | None,
        generation_manager: IndexGenerationManager,
    ) -> None:
        self._indexing_service = indexing_service
        self._drive_loader = drive_loader
        self._discord_loader = discord_loader
        self._hatenablog_loader = hatenablog_loader
        self._crafters_colony_loader = crafters_colony_loader
        self._x_loader = x_loader
        self._generation_manager = generation_manager

    def execute(self, request: BuildIndexRequest) -> IndexBuildResult:
        if request.full_rebuild and request.stage_selection:
            raise ValueError(
                "A full rebuild cannot select partial stages; "
                "run index build --full-rebuild without --stage"
            )
        validate_index_stage_names(request.stage_selection)
        if request.stage_selection:
            validate_enabled = getattr(
                self._indexing_service,
                "validate_stage_selection",
                None,
            )
            if callable(validate_enabled):
                validate_enabled(request.stage_selection)
            resolve_selection = getattr(
                self._indexing_service,
                "resolve_stage_selection",
                None,
            )
            if callable(resolve_selection):
                request = replace(
                    request,
                    stage_selection=resolve_selection(request.stage_selection),
                )
        return self._execute(
            request,
            operation="build",
            skip_if_unchanged=False,
            rebuild_derived=request.stage_selection is None,
        )

    def execute_incremental(self, request: BuildIndexRequest) -> IndexBuildResult:
        if request.full_rebuild:
            raise ValueError(
                "Index update cannot perform a full rebuild; "
                "use index build --full-rebuild"
            )
        if request.stage_selection:
            raise ValueError(
                "Index update cannot select partial stages; use index build --stage"
            )
        return self._execute(
            request,
            operation="update",
            skip_if_unchanged=True,
            rebuild_derived=True,
        )

    def _execute(
        self,
        request: BuildIndexRequest,
        *,
        operation: str,
        skip_if_unchanged: bool,
        rebuild_derived: bool,
    ) -> IndexBuildResult:
        report_index_progress(
            request.progress_callback,
            phase="preparing",
        )
        run_id = self._generation_manager.new_run_id("index")
        staging_dir: Path | None = None
        with self._generation_manager.lease(run_id=run_id) as lease:
            try:
                partial_base_snapshot: IndexSnapshot | None = None
                partial_base_manifest: SourceStateManifest | None = None
                if request.stage_selection:
                    (
                        partial_base_snapshot,
                        partial_base_manifest,
                    ) = self._load_current_source_manifest()
                    if (
                        partial_base_snapshot is None
                        or partial_base_snapshot.is_legacy
                        or partial_base_manifest is None
                    ):
                        raise ValueError(
                            "A partial stage build requires a valid current "
                            "source manifest; run index update or index build "
                            "without --stage first"
                        )
                    if not self._current_snapshot_is_valid(
                        partial_base_snapshot
                    ):
                        raise ValueError(
                            "A partial stage build requires a valid current "
                            "index snapshot; run index update or index build "
                            "without --stage first"
                        )
                self._indexing_service.prepare_build(
                    full_rebuild=request.full_rebuild,
                    refresh_sources=request.refresh_sources,
                )
                lease.assert_owned()

                loaded = 0
                if request.refresh_sources:
                    loaded = self._load_sources(
                        progress_callback=request.progress_callback,
                        lease=lease,
                    )

                discord_sync_id = ""
                if self._discord_loader is not None:
                    current_sync_id = getattr(
                        self._discord_loader,
                        "current_sync_id",
                        None,
                    )
                    if callable(current_sync_id):
                        discord_sync_id = str(current_sync_id() or "").strip()

                prepared_source_state = self._indexing_service.prepare_source_state(
                    stage_selection=request.stage_selection,
                )
                if request.stage_selection:
                    current_snapshot = partial_base_snapshot
                    previous_source_manifest = partial_base_manifest
                else:
                    current_snapshot, previous_source_manifest = (
                        self._load_current_source_manifest()
                    )
                if (
                    request.stage_selection
                    and previous_source_manifest is not None
                    and (
                        previous_source_manifest.items
                        != prepared_source_state.manifest.items
                        or previous_source_manifest.config_hash
                        != prepared_source_state.manifest.config_hash
                    )
                ):
                    raise ValueError(
                        "A partial stage build cannot publish after source "
                        "content, ACL, deletion, or index configuration changes; "
                        "run index update or index build without --stage"
                    )
                change_summary = compare_source_manifests(
                    previous=previous_source_manifest,
                    current=prepared_source_state.manifest,
                )
                previous_tombstones = (
                    previous_source_manifest.tombstones
                    if previous_source_manifest is not None
                    else tuple()
                )
                prepared_source_state = replace(
                    prepared_source_state,
                    manifest=retain_source_tombstones(
                        previous=previous_source_manifest,
                        current=prepared_source_state.manifest,
                        retention_days=self._source_tombstone_retention_days(),
                    ),
                )
                change_summary = replace(
                    change_summary,
                    tombstones_changed=(
                        previous_tombstones
                        != prepared_source_state.manifest.tombstones
                    ),
                )
                lease.assert_owned()

                if (
                    skip_if_unchanged
                    and current_snapshot is not None
                    and not current_snapshot.is_legacy
                    and not change_summary.has_changes
                    and self._current_snapshot_is_valid(current_snapshot)
                    and self._discord_allows_no_change_skip(
                        snapshot=current_snapshot,
                        sync_id=discord_sync_id,
                    )
                ):
                    self._indexing_service.assert_source_state_unchanged(
                        expected=prepared_source_state,
                        stage_selection=request.stage_selection,
                    )
                    lease.assert_owned()
                    return self._unchanged_result(
                        loaded_sources=loaded,
                        snapshot=current_snapshot,
                        prepared_source_state=prepared_source_state,
                        change_summary=change_summary,
                    )

                staging_dir = self._generation_manager.prepare_staging(
                    run_id=run_id,
                    seed_current=bool(request.stage_selection),
                )
                build_result = self._indexing_service.build_from_prepared_sources(
                    loaded_sources=loaded,
                    full_rebuild=request.full_rebuild,
                    stage_selection=request.stage_selection,
                    allow_cancel=request.allow_cancel,
                    cancel_event=request.cancel_event,
                    artifact_root=staging_dir,
                    prepared_source_state=prepared_source_state,
                    rebuild_derived=rebuild_derived,
                    progress_callback=request.progress_callback,
                )
                self._indexing_service.assert_source_state_unchanged(
                    expected=prepared_source_state,
                    stage_selection=request.stage_selection,
                )
                lease.assert_owned()
                self._generation_manager.write_manifest(
                    run_id=run_id,
                    staging_dir=staging_dir,
                    build_metadata={
                        "loaded_sources": build_result.loaded_sources,
                        "documents": build_result.documents,
                        "chunks": build_result.chunks,
                        "full_rebuild": request.full_rebuild,
                        "refresh_sources": request.refresh_sources,
                        "stage_selection": list(request.stage_selection or ()),
                        "operation": operation,
                        "status": "published",
                        "source_manifest_hash": (
                            build_result.source_manifest_hash
                        ),
                        "source_changes": change_summary.as_payload(),
                        "embedding": build_result.embedding or {},
                        "discord_lifecycle_reconciled": (
                            build_result.discord_lifecycle_reconciled
                        ),
                        "discord_source_sync_id": discord_sync_id,
                    },
                )
                validation = self._generation_manager.validate(
                    staging_dir=staging_dir
                )
                if (
                    self._discord_loader is not None
                    and build_result.discord_lifecycle_reconciled
                    and discord_sync_id
                ):
                    validate_discord = getattr(
                        self._discord_loader,
                        "validate_index_artifacts",
                        None,
                    )
                    if not callable(validate_discord):
                        raise RuntimeError(
                            "Discord lifecycle validator is unavailable"
                        )
                    validated = validate_discord(
                        sync_id=discord_sync_id,
                        chunks_path=staging_dir / "chunks" / "chunks.jsonl",
                        chunks_dir=staging_dir / "chunks",
                    )
                    if not validated:
                        raise RuntimeError(
                            "Discord lifecycle generation changed during index build"
                        )
                lease.assert_owned()
                self._indexing_service.assert_source_state_unchanged(
                    expected=prepared_source_state,
                    stage_selection=request.stage_selection,
                )
                lease.assert_owned()
                published = self._generation_manager.publish(
                    run_id=run_id,
                    staging_dir=staging_dir,
                )
                lifecycle_marked = False
                if (
                    self._discord_loader is not None
                    and build_result.discord_lifecycle_reconciled
                ):
                    mark_published = getattr(
                        self._discord_loader,
                        "mark_index_published",
                        None,
                    )
                    if callable(mark_published):
                        mark_kwargs = {
                            "snapshot_id": published.snapshot.snapshot_id,
                            "chunks_path": published.snapshot.chunks_path,
                            "chunks_dir": published.snapshot.chunks_dir,
                        }
                        if discord_sync_id:
                            mark_kwargs["sync_id"] = discord_sync_id
                        lifecycle_marked = bool(mark_published(**mark_kwargs))
                elif self._discord_loader is not None:
                    logger.warning(
                        "Discord lifecycle remains pending because not all "
                        "dependent chunk stages were reconciled"
                    )

                cache_compaction: dict[str, object] = {
                    "status": "skipped",
                    "reason": "disabled",
                }
                if self._indexing_service.embedding_cache_compaction_enabled():
                    try:
                        cache_compaction = (
                            self._indexing_service.compact_embedding_cache(
                                build_result.embedding_cache_keys
                            )
                        )
                    except Exception as exc:
                        logger.warning(
                            "Embedding cache compaction failed after index publish",
                            exc_info=True,
                        )
                        cache_compaction = {
                            "status": "failed",
                            "error_type": type(exc).__name__,
                        }

                result_metadata = dict(build_result.metadata or {})
                result_metadata.update(
                    {
                        "cache_compaction": cache_compaction,
                        "discord_lifecycle_marked": lifecycle_marked,
                    }
                )
                return replace(
                    build_result,
                    index_dir=published.snapshot.index_dir,
                    snapshot_id=published.snapshot.snapshot_id,
                    previous_snapshot_id=published.previous_snapshot_id,
                    manifest_path=published.snapshot.manifest_path,
                    validation=asdict(validation),
                    operation=operation,
                    status="published",
                    published=True,
                    change_summary=change_summary.as_payload(),
                    metadata=result_metadata,
                )
            except BaseException:
                if staging_dir is not None:
                    self._generation_manager.discard_staging(staging_dir)
                raise

    def _load_sources(
        self,
        *,
        progress_callback: IndexProgressCallback | None,
        lease: FileIndexingLease,
    ) -> int:
        loaders = tuple(
            (name, loader)
            for name, loader in (
                ("discord", self._discord_loader),
                ("google_drive", self._drive_loader),
                ("hatenablog", self._hatenablog_loader),
                ("crafters_colony", self._crafters_colony_loader),
                ("x", self._x_loader),
            )
            if loader is not None
        )
        loaded = 0
        for current, (name, loader) in enumerate(loaders, start=1):
            report_index_progress(
                progress_callback,
                phase="source_fetch",
                item=name,
                current=current,
                total=len(loaders),
            )
            loaded += loader.load()
            lease.assert_owned()
        return loaded

    def _load_current_source_manifest(
        self,
    ) -> tuple[IndexSnapshot | None, SourceStateManifest | None]:
        resolver = self._generation_manager.resolver
        try:
            snapshot = resolver.resolve_pointer(resolver.current_pointer)
        except Exception:
            logger.warning(
                "Current index pointer is invalid; incremental update will rebuild",
                exc_info=True,
            )
            return None, None
        if snapshot is None or snapshot.is_legacy:
            return snapshot, None
        try:
            manifest = load_source_manifest(
                snapshot.release_dir / SOURCE_MANIFEST_FILE_NAME
            )
        except Exception:
            logger.warning(
                "Current source manifest is unavailable; incremental update will rebuild",
                exc_info=True,
            )
            return snapshot, None
        return snapshot, manifest

    def _current_snapshot_is_valid(self, snapshot: IndexSnapshot) -> bool:
        try:
            self._generation_manager.validate(
                staging_dir=snapshot.release_dir
            )
        except Exception:
            logger.warning(
                "Current index snapshot failed validation and cannot be reused",
                exc_info=True,
            )
            return False
        return True

    def _source_tombstone_retention_days(self) -> int:
        configured = getattr(
            self._indexing_service,
            "source_tombstone_retention_days",
            None,
        )
        return max(0, int(configured())) if callable(configured) else 90

    def _discord_allows_no_change_skip(
        self,
        *,
        snapshot: IndexSnapshot,
        sync_id: str,
    ) -> bool:
        if self._discord_loader is None or not sync_id:
            return True
        mark_published = getattr(
            self._discord_loader,
            "mark_index_published",
            None,
        )
        if not callable(mark_published):
            return False
        marked = bool(
            mark_published(
                snapshot_id=snapshot.snapshot_id,
                sync_id=sync_id,
                chunks_path=snapshot.chunks_path,
                chunks_dir=snapshot.chunks_dir,
            )
        )
        if not marked:
            logger.info(
                "Discord lifecycle still has pending source changes; "
                "incremental update will rebuild"
            )
        return marked

    def _unchanged_result(
        self,
        *,
        loaded_sources: int,
        snapshot: IndexSnapshot,
        prepared_source_state: PreparedSourceState,
        change_summary: SourceChangeSummary,
    ) -> IndexBuildResult:
        build_metadata = self._snapshot_build_metadata(snapshot)
        documents = _nonnegative_int(
            build_metadata.get("documents"),
            default=len(prepared_source_state.documents),
        )
        chunks = _nonnegative_int(build_metadata.get("chunks"), default=0)
        previous_snapshot_id = ""
        try:
            pointer = json.loads(
                self._generation_manager.resolver.current_pointer.read_text(
                    encoding="utf-8"
                )
            )
            if isinstance(pointer, dict):
                previous_snapshot_id = str(
                    pointer.get("previous_snapshot_id") or ""
                )
        except Exception:
            logger.debug("Could not read previous snapshot ID", exc_info=True)
        return IndexBuildResult(
            loaded_sources=loaded_sources,
            documents=documents,
            chunks=chunks,
            index_dir=snapshot.index_dir,
            snapshot_id=snapshot.snapshot_id,
            previous_snapshot_id=previous_snapshot_id,
            manifest_path=snapshot.manifest_path,
            discord_lifecycle_reconciled=True,
            operation="update",
            status="skipped",
            published=False,
            skip_reason="no_source_or_index_contract_changes",
            source_manifest_hash=prepared_source_state.manifest.fingerprint,
            change_summary=change_summary.as_payload(),
            embedding={
                "status": "skipped",
                "reason": "no_source_or_index_contract_changes",
            },
            metadata={
                "current_snapshot_reused": True,
                "snapshot_id": snapshot.snapshot_id,
            },
        )

    @staticmethod
    def _snapshot_build_metadata(snapshot: IndexSnapshot) -> dict[str, object]:
        if snapshot.manifest_path is None:
            return {}
        try:
            payload = json.loads(snapshot.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(payload, dict):
            return {}
        build = payload.get("build")
        return dict(build) if isinstance(build, dict) else {}


def _nonnegative_int(value: object, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default
