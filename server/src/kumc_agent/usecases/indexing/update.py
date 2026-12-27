from __future__ import annotations

from dataclasses import dataclass
import threading

from kumc_agent.features.indexing.progress import IndexProgressCallback
from kumc_agent.features.indexing.service import IndexBuildResult, IndexingService
from kumc_agent.usecases.indexing.build import BuildIndexUsecase, BuildIndexRequest


@dataclass(frozen=True)
class UpdateIndexRequest:
    refresh_sources: bool = True
    full_rebuild: bool = False
    stage_selection: tuple[str, ...] | None = None
    allow_cancel: bool = False
    cancel_event: threading.Event | None = None
    progress_callback: IndexProgressCallback | None = None


class UpdateIndexUsecase:
    def __init__(self, *, build_usecase: BuildIndexUsecase, indexing_service: IndexingService) -> None:
        self._build_usecase = build_usecase
        self._indexing_service = indexing_service

    def execute(self, request: UpdateIndexRequest) -> IndexBuildResult:
        if request.full_rebuild:
            raise ValueError(
                "Index update cannot perform a full rebuild; "
                "use index build --full-rebuild"
            )
        if request.stage_selection:
            raise ValueError(
                "Index update cannot select partial stages; use index build --stage"
            )
        return self._build_usecase.execute_incremental(
            BuildIndexRequest(
                refresh_sources=request.refresh_sources,
                full_rebuild=False,
                stage_selection=None,
                allow_cancel=request.allow_cancel,
                cancel_event=request.cancel_event,
                progress_callback=request.progress_callback,
            )
        )
