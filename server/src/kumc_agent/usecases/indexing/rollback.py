from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kumc_agent.features.indexing.snapshot import IndexGenerationManager


@dataclass(frozen=True)
class RollbackIndexResult:
    snapshot_id: str
    rolled_back_from_snapshot_id: str
    index_dir: Path
    manifest_path: Path | None


class RollbackIndexUsecase:
    def __init__(self, *, generation_manager: IndexGenerationManager) -> None:
        self._generation_manager = generation_manager

    def execute(self) -> RollbackIndexResult:
        run_id = self._generation_manager.new_run_id("rollback")
        with self._generation_manager.lease(run_id=run_id) as lease:
            current = self._generation_manager.resolver.resolve()
            lease.assert_owned()
            rolled_back = self._generation_manager.rollback_to_previous()
            lease.assert_owned()
            return RollbackIndexResult(
                snapshot_id=rolled_back.snapshot_id,
                rolled_back_from_snapshot_id=current.snapshot_id,
                index_dir=rolled_back.index_dir,
                manifest_path=rolled_back.manifest_path,
            )
