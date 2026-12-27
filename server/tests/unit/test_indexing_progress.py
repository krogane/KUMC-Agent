from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


from kumc_agent.features.indexing.progress import IndexProgress
from kumc_agent.features.indexing.service import IndexBuildResult, IndexingService
from kumc_agent.frontends.discord.app import (
    _build_indexing_blocked_message,
    _format_index_progress,
)
from kumc_agent.usecases.indexing.build import BuildIndexUsecase
from kumc_agent.usecases.indexing.update import (
    UpdateIndexRequest,
    UpdateIndexUsecase,
)


class _RecordingLoader:
    def __init__(self, *, name: str, calls: list[str]) -> None:
        self._name = name
        self._calls = calls

    def load(self) -> int:
        self._calls.append(self._name)
        return 1


class _Lease:
    def __init__(self) -> None:
        self.assert_owned_calls = 0

    def assert_owned(self) -> None:
        self.assert_owned_calls += 1


class _CapturingBuildUsecase:
    def __init__(self) -> None:
        self.request = None

    def execute_incremental(self, request):  # noqa: ANN001
        self.request = request
        return IndexBuildResult(
            loaded_sources=0,
            documents=0,
            chunks=0,
            index_dir=ROOT / "data" / "index",
        )


class IndexingProgressTests(unittest.TestCase):
    def test_discord_progress_messages_cover_every_requested_phase(self) -> None:
        cases = (
            (IndexProgress(phase="preparing"), "インデックス更新を準備中"),
            (
                IndexProgress(
                    phase="source_fetch",
                    item="google_drive",
                    current=2,
                    total=5,
                ),
                "Google Driveのデータを取得中: 2/5",
            ),
            (
                IndexProgress(
                    phase="initial_chunk",
                    item="sparse_second_recursive",
                    current=3,
                    total=3,
                ),
                "初期チャンクを生成中（sparse second rec）: 3/3",
            ),
            (
                IndexProgress(
                    phase="summary_chunk",
                    item="summary",
                    current=3,
                    total=3,
                ),
                "要約チャンクを生成中（summary）: 3/3",
            ),
            (IndexProgress(phase="embedding"), "チャンクを埋め込み中"),
        )

        for progress, expected in cases:
            with self.subTest(phase=progress.phase, item=progress.item):
                self.assertEqual(_format_index_progress(progress), expected)

    def test_blocked_query_message_includes_progress_and_existing_estimate(self) -> None:
        message = _build_indexing_blocked_message(
            progress=IndexProgress(
                phase="source_fetch",
                item="x",
                current=5,
                total=5,
            ),
            started_at=datetime(
                2026,
                8,
                4,
                9,
                0,
                tzinfo=ZoneInfo("Asia/Tokyo"),
            ),
            estimate_min_minutes=30,
            estimate_max_minutes=60,
        )

        self.assertIn("現在の進捗: Xのデータを取得中: 5/5", message)
        self.assertIn("更新開始時刻: 2026/08/04 09:00 (JST)", message)
        self.assertIn("終了目安: 2026/08/04 09:30〜2026/08/04 10:00 (JST)", message)

    def test_source_progress_uses_discord_drive_hatena_crafters_x_order(self) -> None:
        calls: list[str] = []
        loaders = {
            name: _RecordingLoader(name=name, calls=calls)
            for name in (
                "discord",
                "google_drive",
                "hatenablog",
                "crafters_colony",
                "x",
            )
        }
        usecase = BuildIndexUsecase(
            indexing_service=SimpleNamespace(),  # type: ignore[arg-type]
            drive_loader=loaders["google_drive"],  # type: ignore[arg-type]
            discord_loader=loaders["discord"],  # type: ignore[arg-type]
            hatenablog_loader=loaders["hatenablog"],  # type: ignore[arg-type]
            crafters_colony_loader=loaders["crafters_colony"],  # type: ignore[arg-type]
            x_loader=loaders["x"],  # type: ignore[arg-type]
            generation_manager=SimpleNamespace(),  # type: ignore[arg-type]
        )
        progress: list[IndexProgress] = []
        lease = _Lease()

        loaded = usecase._load_sources(  # noqa: SLF001
            progress_callback=progress.append,
            lease=lease,
        )

        expected_order = [
            "discord",
            "google_drive",
            "hatenablog",
            "crafters_colony",
            "x",
        ]
        self.assertEqual(loaded, 5)
        self.assertEqual(calls, expected_order)
        self.assertEqual([event.item for event in progress], expected_order)
        self.assertEqual([event.current for event in progress], [1, 2, 3, 4, 5])
        self.assertTrue(all(event.total == 5 for event in progress))
        self.assertEqual(lease.assert_owned_calls, 5)

    def test_chunk_progress_denominators_use_enabled_stages(self) -> None:
        service = object.__new__(IndexingService)
        service._runtime = SimpleNamespace(  # type: ignore[attr-defined]
            indexing=SimpleNamespace(
                stages=SimpleNamespace(
                    second_recursive_enabled=True,
                    sparse_second_recursive_enabled=True,
                    summary_enabled=True,
                )
            )
        )

        initial, summary = service._chunk_progress_stage_groups(  # noqa: SLF001
            selected=set()
        )

        self.assertEqual(
            initial,
            [
                "first_recursive",
                "second_recursive",
                "sparse_second_recursive",
            ],
        )
        self.assertEqual(summary, ["summary"])

        service._runtime.indexing.stages = SimpleNamespace(  # type: ignore[attr-defined]
            second_recursive_enabled=False,
            sparse_second_recursive_enabled=True,
            summary_enabled=True,
        )
        initial, summary = service._chunk_progress_stage_groups(  # noqa: SLF001
            selected=set()
        )
        self.assertEqual(initial, ["first_recursive"])
        self.assertEqual(summary, ["summary"])

    def test_update_request_forwards_progress_callback(self) -> None:
        build = _CapturingBuildUsecase()
        callback = lambda progress: None
        subject = UpdateIndexUsecase(
            build_usecase=build,  # type: ignore[arg-type]
            indexing_service=SimpleNamespace(),  # type: ignore[arg-type]
        )

        subject.execute(UpdateIndexRequest(progress_callback=callback))

        self.assertIsNotNone(build.request)
        self.assertIs(build.request.progress_callback, callback)


if __name__ == "__main__":
    unittest.main()
