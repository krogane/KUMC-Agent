from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import logging
import threading
import time
from zoneinfo import ZoneInfo

from kumc_agent.config.schema import RuntimeConfig
from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.features.indexing.lock import IndexingLockedError
from kumc_agent.features.indexing.progress import IndexProgress
from kumc_agent.features.scheduling import (
    AutoIndexExecutionResult,
    AutoIndexSchedule,
    AutoIndexScheduler,
    FileAutoIndexSchedulerStateStore,
)
from kumc_agent.frontends.discord.commands import (
    parse_interaction_command,
    parse_message_command,
)
from kumc_agent.frontends.discord.job_control import (
    ManagedDiscordJob,
    StopRequestStatus,
    request_job_cancellation,
)
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.runtime.maintenance import MaintenanceGate
from kumc_agent.runtime.ownership import assert_kumc_runtime_ownership
from kumc_agent.usecases.chat.entry import ChatEntryRequest, ChatProgressStage
from kumc_agent.usecases.eval.ragas import EvaluateRagasRequest
from kumc_agent.usecases.indexing.update import UpdateIndexRequest
from kumc_agent.usecases.warmup.run import WarmupRequest
from kumc_agent.utils.logging import configure_logging, default_execution_log_path

logger = logging.getLogger(__name__)
_JST = ZoneInfo("Asia/Tokyo")
_ANSWER_PROMPT_LOG_FILENAME = "answer_prompts.jsonl"
_DISCORD_MESSAGE_MAX_CHARACTERS = 2_000
_CHAT_PROGRESS_MESSAGES: dict[ChatProgressStage, str] = {
    "openclaw": "エージェントが考えています...",
    "rag": "KUMCデータベースを検索...",
    "rag_result_check": "検索結果を確認...",
}
_INDEX_SOURCE_LABELS = {
    "discord": "Discord",
    "google_drive": "Google Drive",
    "hatenablog": "hatenablog",
    "crafters_colony": "crafters colony",
    "x": "X",
}
_INDEX_INITIAL_CHUNK_LABELS = {
    "first_recursive": "first rec",
    "second_recursive": "second rec",
    "sparse_second_recursive": "sparse second rec",
}
_INDEX_SUMMARY_CHUNK_LABELS = {
    "summary": "summary",
}


@dataclass(frozen=True)
class _ChatRenderUpdate:
    kind: str
    text: str


def _split_discord_message(
    text: str,
    *,
    max_characters: int = _DISCORD_MESSAGE_MAX_CHARACTERS,
) -> list[str]:
    """Split content without exceeding Discord's per-message character limit."""
    if max_characters <= 0:
        raise ValueError("max_characters must be greater than zero.")

    remaining = str(text or "")
    if not remaining:
        return [""]

    chunks: list[str] = []
    while len(remaining) > max_characters:
        split_at = remaining.rfind("\n", 0, max_characters)
        if split_at <= 0:
            split_at = max_characters
        else:
            split_at += 1
        chunks.append(remaining[:split_at])
        remaining = remaining[split_at:]
    if remaining:
        chunks.append(remaining)
    return chunks


class _DiscordChatRenderer:
    """Renders streamed updates and splits a final answer across messages."""

    def __init__(
        self,
        *,
        message: object,
        channel: object,
        event_loop: asyncio.AbstractEventLoop,
        started_at: float,
        edit_interval_seconds: float,
        initial_text: str,
        maintenance: MaintenanceGate | None = None,
    ) -> None:
        self._message = message
        self._channel = channel
        self._event_loop = event_loop
        self._started_at = started_at
        self._edit_interval_seconds = max(0.0, float(edit_interval_seconds))
        self._updates: asyncio.Queue[_ChatRenderUpdate] = asyncio.Queue(maxsize=1)
        launch = event_loop.create_task if maintenance is None else maintenance.spawn
        self._task = launch(self._run())
        self._pending_worker_lock = threading.Lock()
        self._pending_worker_update: _ChatRenderUpdate | None = None
        self._worker_delivery_scheduled = False
        self._accepting_updates = True
        self._closed = False
        self._answer_started = False
        self._partial_answer_rendered = False
        self._last_text = initial_text
        self._last_edit_at = time.perf_counter()
        self._first_answer_edit_at: float | None = None

    @property
    def ttft_seconds(self) -> float | None:
        if self._first_answer_edit_at is None:
            return None
        return max(0.0, self._first_answer_edit_at - self._started_at)

    @property
    def streamed_answer(self) -> bool:
        return self._partial_answer_rendered

    def report_progress(self, text: str) -> None:
        self._submit_from_worker(_ChatRenderUpdate(kind="progress", text=text))

    def report_answer(self, text: str) -> None:
        normalized = str(text or "")
        if normalized:
            self._submit_from_worker(
                _ChatRenderUpdate(kind="answer", text=normalized)
            )

    async def finish(self, text: str) -> None:
        await self._finish_with(_ChatRenderUpdate(kind="final", text=str(text or "")))

    async def abort(self, text: str) -> None:
        terminal = _ChatRenderUpdate(kind="terminal", text=str(text or ""))
        if self._closed or self._task.done():
            try:
                await self._task
            except Exception:
                pass
            await self._edit(terminal.text)
            self._closed = True
            return
        await self._finish_with(terminal)

    def _submit_from_worker(self, update: _ChatRenderUpdate) -> None:
        if not self._accepting_updates:
            return
        should_schedule = False
        with self._pending_worker_lock:
            existing = self._pending_worker_update
            if (
                existing is not None
                and existing.kind == "answer"
                and update.kind == "progress"
            ):
                update = existing
            self._pending_worker_update = update
            if not self._worker_delivery_scheduled:
                self._worker_delivery_scheduled = True
                should_schedule = True
        if not should_schedule:
            return
        try:
            self._event_loop.call_soon_threadsafe(self._deliver_worker_update)
        except RuntimeError:
            with self._pending_worker_lock:
                self._worker_delivery_scheduled = False
            logger.debug("Discord stream event loop is already closed.")

    def _deliver_worker_update(self) -> None:
        with self._pending_worker_lock:
            update = self._pending_worker_update
            self._pending_worker_update = None
            self._worker_delivery_scheduled = False
        if update is None:
            return
        if not self._accepting_updates or self._closed:
            return
        self._replace_pending(update)

    def _replace_pending(self, update: _ChatRenderUpdate) -> None:
        existing: _ChatRenderUpdate | None = None
        try:
            existing = self._updates.get_nowait()
        except asyncio.QueueEmpty:
            pass
        if (
            existing is not None
            and existing.kind == "answer"
            and update.kind == "progress"
        ):
            update = existing
        self._updates.put_nowait(update)

    async def _finish_with(self, update: _ChatRenderUpdate) -> None:
        if self._closed:
            await self._edit(update.text)
            return
        self._accepting_updates = False
        self._replace_pending(update)
        await self._task

    async def _run(self) -> None:
        while True:
            update = await self._updates.get()
            if update.kind not in {"final", "terminal"}:
                update = await self._coalesce_until_edit(update)

            if update.kind == "progress" and self._answer_started:
                continue
            chunks = _split_discord_message(update.text)
            should_send_continuations = (
                update.kind in {"final", "terminal"} and len(chunks) > 1
            )
            if update.text != self._last_text or should_send_continuations:
                await self._render(update=update, chunks=chunks)
                self._last_text = update.text
                self._last_edit_at = time.perf_counter()

            if update.kind in {"answer", "final"} and update.text:
                self._answer_started = True
                if update.kind == "answer":
                    self._partial_answer_rendered = True
                if self._first_answer_edit_at is None:
                    self._first_answer_edit_at = time.perf_counter()
            if update.kind in {"final", "terminal"}:
                self._closed = True
                return

    async def _coalesce_until_edit(
        self,
        update: _ChatRenderUpdate,
    ) -> _ChatRenderUpdate:
        while True:
            delay = max(
                0.0,
                self._edit_interval_seconds - (time.perf_counter() - self._last_edit_at),
            )
            if delay <= 0:
                break
            try:
                update = await asyncio.wait_for(self._updates.get(), timeout=delay)
            except asyncio.TimeoutError:
                break
            if update.kind in {"final", "terminal"}:
                return update

        while True:
            try:
                newer = self._updates.get_nowait()
            except asyncio.QueueEmpty:
                break
            if update.kind == "answer" and newer.kind == "progress":
                continue
            update = newer
            if update.kind in {"final", "terminal"}:
                break
        return update

    async def _render(
        self,
        *,
        update: _ChatRenderUpdate,
        chunks: list[str],
    ) -> None:
        await self._edit(chunks[0])
        if update.kind not in {"final", "terminal"}:
            return
        send = getattr(self._channel, "send", None)
        if not callable(send):
            raise RuntimeError("Discord channel does not support sending messages.")
        for chunk in chunks[1:]:
            await send(chunk, silent=True)

    async def _edit(self, text: str) -> None:
        edit = getattr(self._message, "edit", None)
        if not callable(edit):
            raise RuntimeError("Discord message does not support editing.")
        await edit(content=text)


def _format_index_progress(progress: IndexProgress) -> str:
    if progress.phase == "source_fetch":
        label = _INDEX_SOURCE_LABELS.get(progress.item, progress.item)
        return f"{label}のデータを取得中: {progress.current}/{progress.total}"
    if progress.phase == "initial_chunk":
        label = _INDEX_INITIAL_CHUNK_LABELS.get(progress.item, progress.item)
        return (
            f"初期チャンクを生成中（{label}）: "
            f"{progress.current}/{progress.total}"
        )
    if progress.phase == "summary_chunk":
        label = _INDEX_SUMMARY_CHUNK_LABELS.get(progress.item, progress.item)
        return (
            f"要約チャンクを生成中（{label}）: "
            f"{progress.current}/{progress.total}"
        )
    if progress.phase == "embedding":
        return "チャンクを埋め込み中"
    return "インデックス更新を準備中"


def _format_jst(value: datetime) -> str:
    return value.astimezone(_JST).strftime("%Y/%m/%d %H:%M")


def _build_indexing_blocked_message(
    *,
    progress: IndexProgress,
    started_at: datetime,
    estimate_min_minutes: int,
    estimate_max_minutes: int,
) -> str:
    min_end = started_at + timedelta(minutes=estimate_min_minutes)
    max_end = started_at + timedelta(minutes=estimate_max_minutes)
    if min_end == max_end:
        estimate = _format_jst(min_end)
    else:
        estimate = f"{_format_jst(min_end)}〜{_format_jst(max_end)}"
    return (
        "インデックス更新中のため、クエリ受付を停止しています。\n"
        f"現在の進捗: {_format_index_progress(progress)}\n"
        f"更新開始時刻: {_format_jst(started_at)} (JST)\n"
        f"終了目安: {estimate} (JST)"
    )


def build_discord_access_context(
    message: object,
    *,
    admin_user_ids: list[int],
) -> AccessContext:
    author = getattr(message, "author", None)
    user_id = str(getattr(author, "id", "") or "").strip()
    guild = getattr(message, "guild", None)
    guild_id = str(getattr(guild, "id", "") or "").strip()
    channel = getattr(message, "channel", None)
    current_channel_id = str(getattr(channel, "id", "") or "").strip()
    parent_id = str(getattr(channel, "parent_id", "") or "").strip()
    channel_id = parent_id or current_channel_id
    thread_id = current_channel_id if parent_id else ""
    roles = tuple(
        dict.fromkeys(
            str(getattr(role, "id", "") or "").strip()
            for role in getattr(author, "roles", [])
            if str(getattr(role, "id", "") or "").strip()
        )
    )
    admin_ids = {str(value) for value in admin_user_ids}
    return AccessContext(
        user_id=user_id,
        guild_id=guild_id,
        channel_id=channel_id,
        thread_id=thread_id,
        role_ids=roles,
        is_admin=bool(user_id and user_id in admin_ids),
    )


def _conversation_scope(message: object) -> str:
    """A follow-up belongs to a caller in one channel or Discord thread."""
    access = build_discord_access_context(message, admin_user_ids=[])
    return f"guild:{access.guild_id}:channel:{access.channel_id}:thread:{access.thread_id}:user:{access.user_id}"


def is_discord_chat_access_allowed(
    access: AccessContext,
    *,
    question_guild_ids: list[int],
) -> bool:
    if access.is_admin:
        return True
    allowed = {str(value) for value in question_guild_ids}
    return bool(access.guild_id and allowed and access.guild_id in allowed)


def _check_discord_startup(config: RuntimeConfig, *, quiet: bool = False) -> None:
    ownership_check = assert_kumc_runtime_ownership(base_dir=config.base_dir)
    if not config.integrations.discord.bot_token:
        raise RuntimeError("KUMC_DISCORD_BOT_TOKEN is not set.")
    if quiet:
        return
    configure_logging(
        config.app.log_level,
        file_path=default_execution_log_path(base_dir=config.base_dir),
    )
    logger.info(
        "Runtime ownership validated. discord_ingress=kumc "
        "auto_index_scheduler=kumc openclaw_role=cli_backend "
        "checked_openclaw_configs=%s checked_openclaw_crons=%s",
        len(ownership_check.checked_config_paths),
        len(ownership_check.checked_cron_paths),
    )


def main(*, maintenance: MaintenanceGate | None = None) -> None:
    import discord
    from kumc_agent.frontends.discord.canary import CanaryChatEntry

    managed = None
    if maintenance is None:
        startup = _check_discord_startup
        admit = lambda fn: fn
        ingress = admit
        spawn = asyncio.create_task
        offload = asyncio.to_thread
    else:
        from kumc_agent.runtime.managed import ManagedGate

        if isinstance(maintenance, ManagedGate):
            managed = maintenance

        def startup(config):
            _check_discord_startup(config, quiet=True)
            if managed is not None:
                managed.preflight(config)

        admit = maintenance.admit
        ingress = maintenance.ingress
        spawn = maintenance.spawn
        offload = maintenance.offload
    context = build_runtime_context(before_initialize=startup)
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    command_prefix = context.config.app.command_prefix.strip()
    index_command_prefix = context.config.app.index_command_prefix.strip()
    heavy_command_prefix = str(
        getattr(getattr(context.config, "heavy", None), "command_prefix", "/heavy")
        or "/heavy"
    ).strip()
    special_channel_names = {
        name.strip()
        for name in context.config.rag.history.special_channel_names
        if name.strip()
    }

    indexing_in_progress = False
    indexing_job: ManagedDiscordJob | None = None
    indexing_started_at: datetime | None = None
    indexing_progress: IndexProgress | None = None
    evaluating_job: ManagedDiscordJob | None = None
    channel_generation_jobs: dict[int, ManagedDiscordJob] = {}
    auto_index_task: asyncio.Task[None] | None = None
    periodic_warmup_task: asyncio.Task[None] | None = None
    answer_record_lock = threading.Lock()
    indexing_progress_lock = threading.Lock()
    warmup_lock = asyncio.Lock()
    auto_index_schedule = AutoIndexSchedule.from_config(context.config.scheduler)
    auto_index_state_store = FileAutoIndexSchedulerStateStore(
        context.config.app.data_dir / "ops" / "auto_index_scheduler.json"
    )
    if maintenance is None:
        auto_index_state_store.validate()

    def _bot_mention_prefixes() -> tuple[str, ...]:
        ids: set[int] = set()
        current_user = client.user
        if current_user is not None and getattr(current_user, "id", None):
            ids.add(int(current_user.id))
        prefixes: list[str] = []
        for user_id in ids:
            prefixes.append(f"<@{user_id}>")
            prefixes.append(f"<@!{user_id}>")
        return tuple(prefixes)

    def _is_special_channel_invocation(message: discord.Message) -> bool:
        if getattr(message, "guild", None) is None:
            return False
        channel_name = str(getattr(message.channel, "name", "") or "").strip()
        return channel_name in special_channel_names

    def _history_scope_for_message(message: discord.Message) -> str:
        return _conversation_scope(message)

    def _question_author_from_message(message: discord.Message) -> str:
        author = getattr(message, "author", None)
        display_name = str(getattr(author, "display_name", "") or "").strip()
        user_name = str(getattr(author, "name", "") or "").strip()
        if display_name and user_name:
            return f"{display_name} (@{user_name})"
        if display_name:
            return display_name
        if user_name:
            return f"@{user_name}"
        return str(getattr(author, "id", "unknown"))

    def _question_user_id(message: discord.Message) -> str:
        value = getattr(getattr(message, "author", None), "id", None)
        return "unknown" if value is None else str(value)

    def _question_username(message: discord.Message) -> str:
        author = getattr(message, "author", None)
        username = str(getattr(author, "name", "") or "").strip()
        if username:
            return username
        display_name = str(getattr(author, "display_name", "") or "").strip()
        if display_name:
            return display_name
        return "unknown"

    def _is_maintenance_authorized_user(author: object) -> bool:
        allow = set(context.config.security.maintenance_command_author_ids)
        if not allow:
            return False
        author_id = getattr(author, "id", None)
        if author_id is None:
            return False
        return int(author_id) in allow

    def _is_maintenance_authorized(message: discord.Message) -> bool:
        return _is_maintenance_authorized_user(getattr(message, "author", None))

    def _request_stop_actions(
        *,
        requester_user_id: str,
        maintenance_authorized: bool,
        channel_id: int,
    ) -> list[str]:
        targets = (
            ("回答生成", channel_generation_jobs.get(channel_id)),
            ("インデックス更新", indexing_job),
            ("評価", evaluating_job),
        )
        messages: list[str] = []
        permission_denied = False
        for label, job in targets:
            status = request_job_cancellation(
                job,
                requester_user_id=requester_user_id,
                maintenance_authorized=maintenance_authorized,
            )
            if status == StopRequestStatus.ACCEPTED:
                messages.append(f"{label}の中止要求を受け付けました。")
            elif status == StopRequestStatus.ALREADY_REQUESTED:
                messages.append(f"{label}は中止処理中です。")
            elif status == StopRequestStatus.DENIED:
                permission_denied = True
        if permission_denied:
            messages.append("権限のない処理は停止していません。")
        if not messages:
            messages.append("停止対象の処理は実行中ではありません。")
        return messages

    def _append_answer_record(
        *,
        message: discord.Message,
        query: str,
        routing_result: dict[str, object] | None,
        answer: str,
        ttft_seconds: float | None,
        total_seconds: float,
        request_id: str | None = None,
    ) -> None:
        if not context.config.ops.answer_record_log_enabled:
            return
        query_text = (query or "").strip()
        answer_text = (answer or "").strip()
        if not query_text or not answer_text:
            return
        record = {
            "timestamp": datetime.now(_JST).isoformat(timespec="seconds"),
            "questioner_user_id": _question_user_id(message),
            "questioner_username": _question_username(message),
            "question": query_text,
            "request_id": request_id,
            "routing_result": routing_result,
            "answer": answer_text,
            "ttft_seconds": (
                round(ttft_seconds, 3) if ttft_seconds is not None else None
            ),
            "total_seconds": round(max(0.0, total_seconds), 3),
        }
        try:
            with answer_record_lock:
                path = context.config.ops.answer_record_log_path
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fw:
                    fw.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("Failed to append answer record.")

    def _append_answer_prompt_record(
        *,
        message: discord.Message,
        query: str,
        routing_result: dict[str, object] | None,
        answer: Answer,
    ) -> None:
        if not context.config.ops.answer_record_log_enabled:
            return
        query_text = (query or "").strip()
        if not query_text:
            return

        prompt_payload = answer.metadata.get("llm_prompt")
        if not isinstance(prompt_payload, dict):
            return
        system_prompt = str(prompt_payload.get("system_prompt") or "").strip()
        user_prompt = str(prompt_payload.get("user_prompt") or "").strip()
        if not system_prompt and not user_prompt:
            return

        record = {
            "timestamp": datetime.now(_JST).isoformat(timespec="seconds"),
            "questioner_user_id": _question_user_id(message),
            "questioner_username": _question_username(message),
            "question": query_text,
            "route": answer.route,
            "request_id": answer.metadata.get("request_id"),
            "routing_result": routing_result,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        try:
            with answer_record_lock:
                path = context.config.ops.answer_record_log_path.with_name(
                    _ANSWER_PROMPT_LOG_FILENAME
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fw:
                    fw.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("Failed to append answer prompt record.")

    def _set_indexing_progress(progress: IndexProgress | None) -> None:
        nonlocal indexing_progress
        with indexing_progress_lock:
            indexing_progress = progress

    def _indexing_blocked_message() -> str:
        started_at = indexing_started_at or datetime.now(_JST)
        with indexing_progress_lock:
            progress = indexing_progress or IndexProgress(phase="preparing")
        return _build_indexing_blocked_message(
            progress=progress,
            started_at=started_at,
            estimate_min_minutes=(
                context.config.ops.index_update_estimate_min_minutes
            ),
            estimate_max_minutes=(
                context.config.ops.index_update_estimate_max_minutes
            ),
        )

    async def _resolve_referenced_message(
        message: discord.Message,
        *,
        reference_cache: dict[int, discord.Message | None],
    ) -> discord.Message | None:
        reference = getattr(message, "reference", None)
        if reference is None:
            return None
        # References must not pull conversation text from another channel that
        # the bot can read but the current caller may not be able to read.
        referenced_channel = getattr(reference, "channel_id", None)
        if referenced_channel is not None and str(referenced_channel) != str(message.channel.id):
            return None
        message_id = getattr(reference, "message_id", None)
        if message_id is None:
            return None
        try:
            message_id_int = int(message_id)
        except (TypeError, ValueError):
            return None
        if message_id_int in reference_cache:
            return reference_cache[message_id_int]

        resolved = getattr(reference, "resolved", None)
        if isinstance(resolved, discord.Message):
            reference_cache[message_id_int] = resolved
            return resolved

        guild = getattr(message, "guild", None)
        channel_id = getattr(reference, "channel_id", None)
        fetch_channel = None
        if guild is not None and channel_id is not None:
            try:
                channel_id_int = int(channel_id)
            except (TypeError, ValueError):
                channel_id_int = None
            if channel_id_int is not None:
                fetch_channel = guild.get_channel_or_thread(channel_id_int)
        if fetch_channel is None:
            fetch_channel = message.channel

        fetch_message = getattr(fetch_channel, "fetch_message", None)
        if not callable(fetch_message):
            reference_cache[message_id_int] = None
            return None
        try:
            referenced = await fetch_message(message_id_int)
        except Exception:
            reference_cache[message_id_int] = None
            return None
        reference_cache[message_id_int] = referenced
        return referenced

    async def _collect_special_channel_history(
        message: discord.Message,
    ) -> list[tuple[str, str, list[str]]]:
        limit = max(0, context.config.rag.history.special_channel_history_limit)
        if limit <= 0:
            return []
        primary_messages: list[discord.Message] = []
        seen_primary_ids: set[int] = set()

        def _add_primary(candidate: discord.Message) -> None:
            text = (candidate.content or "").strip()
            if not text:
                return
            candidate_id = int(getattr(candidate, "id", 0))
            if candidate_id <= 0 or candidate_id in seen_primary_ids:
                return
            seen_primary_ids.add(candidate_id)
            primary_messages.append(candidate)

        try:
            async for item in message.channel.history(limit=limit, before=message, oldest_first=False):
                _add_primary(item)
                if len(primary_messages) >= limit:
                    break
        except Exception:
            logger.exception("Failed to collect special-channel history.")

        reference_cache: dict[int, discord.Message | None] = {}
        all_messages: dict[int, discord.Message] = {
            int(item.id): item for item in primary_messages
        }
        for root in primary_messages:
            current = root
            visited_chain_ids: set[int] = set()
            while True:
                referenced = await _resolve_referenced_message(
                    current,
                    reference_cache=reference_cache,
                )
                if referenced is None:
                    break
                referenced_id = int(getattr(referenced, "id", 0))
                if referenced_id <= 0 or referenced_id in visited_chain_ids:
                    break
                visited_chain_ids.add(referenced_id)
                if referenced_id not in all_messages and (referenced.content or "").strip():
                    all_messages[referenced_id] = referenced
                current = referenced

        ordered = sorted(
            all_messages.values(),
            key=lambda item: (item.created_at, int(item.id)),
        )
        history: list[tuple[str, str, list[str]]] = []
        for item in ordered:
            text = (item.content or "").strip()
            if not text:
                continue
            author = _question_author_from_message(item)
            history.append((f"author: {author}\n{text}", "", []))
        return history

    async def _send_status(
        channel: discord.abc.Messageable | None,
        text: str,
    ) -> None:
        if channel is None:
            logger.info(text)
            return
        await channel.send(text)

    async def _run_build_index_job(
        *,
        job: ManagedDiscordJob,
        channel: discord.abc.Messageable | None,
        history_query: str | None = None,
        announce_start: bool = True,
    ) -> AutoIndexExecutionResult:
        nonlocal indexing_in_progress, indexing_job, indexing_started_at
        indexing_in_progress = True
        indexing_started_at = datetime.now(_JST)
        _set_indexing_progress(IndexProgress(phase="preparing"))
        if announce_start:
            await _send_status(channel, "インデックス更新を開始します。")
        try:
            result = await offload(
                lambda: context.update_index.execute(
                    UpdateIndexRequest(
                        refresh_sources=True,
                        allow_cancel=True,
                        cancel_event=job.cancellation.event,
                        progress_callback=_set_indexing_progress,
                    )
                )
            )
            job.cancellation.raise_if_cancelled()
            if result.published:
                await _run_warmup(trigger="index_update", force=True)
                job.cancellation.raise_if_cancelled()
            if result.status == "skipped":
                await _send_status(
                    channel,
                    (
                        "インデックスに変更はありませんでした。"
                        f" snapshot_id={result.snapshot_id}"
                    ),
                )
                return AutoIndexExecutionResult.success()
            await _send_status(
                channel,
                (
                    "インデックス更新が完了しました。"
                    f" loaded_sources={result.loaded_sources},"
                    f" documents={result.documents}, chunks={result.chunks}"
                ),
            )
            return AutoIndexExecutionResult.success()
        except OperationCancelled:
            await _send_status(channel, "インデックス更新を中止しました。")
            return AutoIndexExecutionResult.failure("index_build_cancelled")
        except IndexingLockedError:
            await _send_status(
                channel,
                "別プロセスでインデックス更新が既に実行中です。",
            )
            return AutoIndexExecutionResult.retry("index_build_locked")
        except RuntimeError as exc:
            if job.cancellation.is_cancelled:
                await _send_status(channel, "インデックス更新を中止しました。")
                return AutoIndexExecutionResult.failure("index_build_cancelled")
            else:
                logger.exception("Index build failed")
                await _send_status(channel, f"インデックス更新に失敗しました: {exc}")
                return AutoIndexExecutionResult.retry(
                    f"index_build_failed:{type(exc).__name__}"
                )
        except asyncio.CancelledError:
            job.cancellation.cancel()
            raise
        except Exception as exc:
            logger.exception("Index build failed")
            await _send_status(channel, f"インデックス更新に失敗しました: {exc}")
            return AutoIndexExecutionResult.retry(
                f"index_build_failed:{type(exc).__name__}"
            )
        finally:
            if indexing_job is job:
                indexing_in_progress = False
                indexing_job = None
                indexing_started_at = None
                _set_indexing_progress(None)

    async def _send_interaction_response(
        interaction: discord.Interaction,
        text: str,
        *,
        ephemeral: bool = False,
    ) -> None:
        if interaction.response.is_done():
            await interaction.followup.send(text, ephemeral=ephemeral)
            return
        await interaction.response.send_message(text, ephemeral=ephemeral)

    async def _run_eval_job(
        *,
        job: ManagedDiscordJob,
        channel: discord.abc.Messageable | None,
    ) -> None:
        nonlocal evaluating_job
        await _send_status(channel, "評価を開始します。")
        try:
            eval_file = context.config.app.eval_dir / "ragas.jsonl"
            result = await offload(
                lambda: context.eval_ragas.execute(
                    EvaluateRagasRequest(
                        eval_file=eval_file,
                        result_path=context.config.app.eval_dir / "result" / "result.json",
                        cancel_event=job.cancellation.event,
                    )
                )
            )
            if job.cancellation.is_cancelled or bool(
                result.ragas_metadata.get("canceled")
            ):
                await _send_status(channel, "評価を中止しました。")
                return
            metric_text = ""
            if result.ragas_metrics:
                ordered_keys = (
                    "answer_relevancy",
                    "faithfulness",
                    "context_precision",
                    "context_recall",
                )
                parts: list[str] = []
                for key in ordered_keys:
                    if key in result.ragas_metrics:
                        parts.append(f"{key}={result.ragas_metrics[key]:.3f}")
                for key in sorted(result.ragas_metrics.keys()):
                    if key in ordered_keys:
                        continue
                    parts.append(f"{key}={result.ragas_metrics[key]:.3f}")
                if parts:
                    metric_text = " metrics=" + ", ".join(parts)
            detail_text = ""
            failed_batches = int(result.ragas_metadata.get("failed_batches", 0) or 0)
            failed_records = int(result.ragas_metadata.get("failed_records", 0) or 0)
            if failed_batches > 0:
                detail_text = f" failed_batches={failed_batches}, failed_records={failed_records}"
            await _send_status(
                channel,
                (
                    "評価が完了しました。"
                    f" total={result.total}, exact_match={result.exact_match:.3f},"
                    f" token_overlap={result.token_overlap:.3f}{metric_text}{detail_text}"
                ),
            )
        except asyncio.CancelledError:
            job.cancellation.cancel()
            raise
        except Exception as exc:
            if job.cancellation.is_cancelled:
                await _send_status(channel, "評価を中止しました。")
            else:
                logger.exception("Eval failed")
                await _send_status(channel, f"評価に失敗しました: {exc}")
        finally:
            if evaluating_job is job:
                evaluating_job = None

    async def _run_chat(
        *,
        job: ManagedDiscordJob,
        message: discord.Message,
        query: str,
        access_context: AccessContext,
        force_fast_mode: bool,
        force_heavy_mode: bool,
        routing_history_override: list[tuple[str, str, list[str]]] | None,
        generation_history_override: list[tuple[str, str, list[str]]] | None,
        append_sources_to_response: bool,
        force_disable_additional_memory: bool,
        extra_mode_instruction: str | None,
    ) -> None:
        channel_id = int(message.channel.id)
        started_at = time.perf_counter()
        answer_finalized = False
        event_loop = asyncio.get_running_loop()
        renderer: _DiscordChatRenderer | None = None

        def _report_progress(stage: ChatProgressStage) -> None:
            if renderer is not None:
                renderer.report_progress(_CHAT_PROGRESS_MESSAGES[stage])

        def _report_answer(text: str) -> None:
            if renderer is not None:
                renderer.report_answer(text)

        try:
            progress_message = await message.channel.send(
                _CHAT_PROGRESS_MESSAGES["openclaw"],
                silent=True,
            )
            renderer = _DiscordChatRenderer(
                message=progress_message,
                channel=message.channel,
                event_loop=event_loop,
                maintenance=maintenance,
                started_at=started_at,
                edit_interval_seconds=getattr(
                    context.config.integrations.discord,
                    "stream_edit_interval_seconds",
                    0.75,
                ),
                initial_text=_CHAT_PROGRESS_MESSAGES["openclaw"],
            )
            answer = await offload(
                lambda: CanaryChatEntry(
                    context.chat_entry, base_dir=context.config.base_dir
                ).execute(
                    ChatEntryRequest(
                        question_time=message.created_at,
                        query=query,
                        access_context=access_context,
                        question_author=_question_author_from_message(message),
                        history_scope=_history_scope_for_message(message),
                        force_fast_mode=force_fast_mode,
                        force_heavy_mode=force_heavy_mode,
                        force_disable_additional_memory=force_disable_additional_memory,
                        routing_history_override=routing_history_override,
                        generation_history_override=generation_history_override,
                        append_sources_to_response=append_sources_to_response,
                        extra_mode_instruction=extra_mode_instruction,
                        cancel_token=job.cancellation,
                        progress_callback=_report_progress,
                        answer_stream_callback=_report_answer,
                    )
                )
            )
            job.cancellation.raise_if_cancelled()
            await renderer.finish(answer.text)
            answer_finalized = True
            total_seconds = max(0.0, time.perf_counter() - started_at)
            ttft_seconds = renderer.ttft_seconds
            logger.info(
                "Chat response completed. route=%s ttft_seconds=%s "
                "total_seconds=%.3f streamed=%s request_id=%s",
                answer.route,
                (
                    f"{ttft_seconds:.3f}"
                    if ttft_seconds is not None
                    else "unavailable"
                ),
                total_seconds,
                renderer.streamed_answer,
                answer.metadata.get("request_id"),
            )
            job.cancellation.raise_if_cancelled()
            routing_result = answer.metadata.get("routing_decision")
            if isinstance(routing_result, dict):
                routing_payload = dict(routing_result)
            else:
                routing_payload = None
            job.cancellation.raise_if_cancelled()
            with job.cancellation.commit_guard():
                _append_answer_record(
                    message=message,
                    query=query,
                    routing_result=routing_payload,
                    answer=answer.text,
                    ttft_seconds=ttft_seconds,
                    total_seconds=total_seconds,
                    request_id=answer.metadata.get("request_id"),
                )
                _append_answer_prompt_record(
                    message=message,
                    query=query,
                    routing_result=routing_payload,
                    answer=answer,
                )
        except OperationCancelled:
            if answer_finalized:
                await message.channel.send(
                    "回答は送信済みです。以降の記録処理を中止しました。"
                )
            elif renderer is not None:
                await renderer.abort("回答生成を中止しました。")
            else:
                await message.channel.send("回答生成を中止しました。")
        except asyncio.CancelledError:
            job.cancellation.cancel()
            if renderer is not None and not answer_finalized:
                try:
                    await asyncio.shield(renderer.abort("回答生成を中止しました。"))
                except Exception:
                    logger.exception("Failed to replace cancelled streamed answer.")
            raise
        except Exception as exc:
            if job.cancellation.is_cancelled:
                if answer_finalized:
                    await message.channel.send(
                        "回答は送信済みです。以降の記録処理を中止しました。"
                    )
                elif renderer is not None:
                    await renderer.abort("回答生成を中止しました。")
                else:
                    await message.channel.send("回答生成を中止しました。")
            else:
                logger.exception("Chat failed")
                error_text = f"エラーが発生しました: {type(exc).__name__}: {exc}"
                if renderer is not None and not answer_finalized:
                    await renderer.abort(error_text)
                else:
                    await message.channel.send(error_text)
        finally:
            if channel_generation_jobs.get(channel_id) is job:
                channel_generation_jobs.pop(channel_id, None)

    def _warmup_skip_reason() -> str | None:
        if warmup_lock.locked():
            return "warmup is running"
        if indexing_in_progress or (
            indexing_job is not None and indexing_job.is_running
        ):
            return "indexing is running"
        if evaluating_job is not None and evaluating_job.is_running:
            return "evaluation is running"
        if any(job.is_running for job in channel_generation_jobs.values()):
            return "answer generation is running"
        return None

    @admit
    async def _run_warmup(*, trigger: str, force: bool = False) -> None:
        if not force:
            reason = _warmup_skip_reason()
            if reason:
                logger.info("Warmup skipped: trigger=%s reason=%s", trigger, reason)
                return

        if force:
            await warmup_lock.acquire()
        else:
            if warmup_lock.locked():
                logger.info("Warmup skipped: trigger=%s reason=warmup is running", trigger)
                return
            await warmup_lock.acquire()
        try:
            result = await offload(
                lambda: context.warmup.execute(WarmupRequest(trigger=trigger))
            )
            if maintenance is not None and result.failed:
                maintenance.fail()
            logger.info(
                "Warmup completed. trigger=%s completed=%s skipped=%s failed=%s",
                trigger,
                result.completed,
                result.skipped,
                result.failed,
            )
        except Exception:
            if maintenance is not None:
                maintenance.fail()
            if managed is None:
                logger.exception("Warmup failed. trigger=%s", trigger)
        finally:
            warmup_lock.release()

    async def _periodic_warmup_loop() -> None:
        interval_minutes = max(0, int(context.config.ops.warmup_interval_minutes))
        if interval_minutes <= 0:
            logger.info("Periodic warmup disabled.")
            return
        interval_seconds = interval_minutes * 60
        logger.info("Periodic warmup scheduler started. interval_minutes=%s", interval_minutes)
        while True:
            await asyncio.sleep(interval_seconds)
            await _run_warmup(trigger="periodic", force=False)

    async def _run_scheduled_index_job() -> AutoIndexExecutionResult:
        nonlocal indexing_job
        if indexing_in_progress or (
            indexing_job is not None and indexing_job.is_running
        ):
            return AutoIndexExecutionResult.retry("indexing_busy")

        job = ManagedDiscordJob(
            kind="index",
            cancellation=CancellationToken(),
        )
        task = spawn(
            _run_build_index_job(
                job=job,
                channel=None,
                history_query="auto_index",
            )
        )
        job.task = task
        indexing_job = job
        return await task

    async def _auto_index_loop() -> None:
        scheduler = AutoIndexScheduler(
            schedule=auto_index_schedule,
            state_store=auto_index_state_store,
            execute=_run_scheduled_index_job,
        )
        if maintenance is None:
            await scheduler.run_forever()
        else:
            await scheduler.run_forever(tick_guard=admit)

    @client.event
    async def on_ready() -> None:
        try:
            if managed is not None and not await managed.connect(client, context):
                return
            if maintenance is not None and not await maintenance.wait_for_activation():
                return
            await _start_jobs()
        except Exception:
            if maintenance is not None:
                maintenance.fail()
            if managed is None:
                raise

    @admit
    async def _start_jobs() -> None:
        nonlocal auto_index_task, periodic_warmup_task
        if maintenance is not None:
            auto_index_state_store.validate()
        if managed is None:
            logger.info("Logged in as %s", client.user)
        await _run_warmup(trigger="startup", force=True)
        if maintenance is not None and not maintenance.accepting:
            return
        if auto_index_task is None or auto_index_task.done():
            auto_index_task = (
                asyncio.create_task(_auto_index_loop())
                if maintenance is None
                else maintenance.supervise(_auto_index_loop(), enabled=auto_index_schedule.enabled)
            )
        if periodic_warmup_task is None or periodic_warmup_task.done():
            periodic_warmup_task = (
                asyncio.create_task(_periodic_warmup_loop())
                if maintenance is None
                else maintenance.supervise(_periodic_warmup_loop(), enabled=int(context.config.ops.warmup_interval_minutes) > 0)
            )
        if maintenance is not None:
            maintenance.mark_ready()

    @client.event
    @ingress
    async def on_interaction(interaction: discord.Interaction) -> None:
        nonlocal indexing_job, evaluating_job
        if interaction.type != discord.InteractionType.application_command:
            return
        if getattr(interaction.user, "bot", False):
            return
        data = interaction.data
        if not isinstance(data, dict):
            return

        parsed = parse_interaction_command(
            name=str(data.get("name") or ""),
            options=data.get("options"),
            heavy_prefix=heavy_command_prefix,
        )
        if parsed.kind == "none":
            return

        if parsed.kind == "build_index":
            if not _is_maintenance_authorized_user(interaction.user):
                await _send_interaction_response(
                    interaction,
                    "このコマンドを実行する権限がありません。",
                    ephemeral=True,
                )
                return
            if indexing_in_progress or (
                indexing_job is not None and indexing_job.is_running
            ):
                await _send_interaction_response(
                    interaction,
                    "インデックス更新は既に実行中です。",
                    ephemeral=True,
                )
                return
            await _send_interaction_response(interaction, "インデックス更新を開始します。")
            job = ManagedDiscordJob(
                kind="index",
                cancellation=CancellationToken(),
            )
            job.task = spawn(
                _run_build_index_job(
                    job=job,
                    channel=interaction.channel,
                    history_query="/ai build-index",
                    announce_start=False,
                )
            )
            indexing_job = job
            return

        if parsed.kind == "eval":
            if not _is_maintenance_authorized_user(interaction.user):
                await _send_interaction_response(
                    interaction,
                    "このコマンドを実行する権限がありません。",
                    ephemeral=True,
                )
                return
            if evaluating_job is not None and evaluating_job.is_running:
                await _send_interaction_response(
                    interaction,
                    "評価は既に実行中です。",
                    ephemeral=True,
                )
                return
            await _send_interaction_response(interaction, "評価を開始します。")
            job = ManagedDiscordJob(
                kind="eval",
                cancellation=CancellationToken(),
            )
            job.task = spawn(
                _run_eval_job(job=job, channel=interaction.channel)
            )
            evaluating_job = job
            return

        if parsed.kind == "stop":
            channel_id = getattr(interaction.channel, "id", None)
            channel_id_int = int(channel_id) if channel_id is not None else -1
            actions = _request_stop_actions(
                requester_user_id=str(getattr(interaction.user, "id", "") or ""),
                maintenance_authorized=_is_maintenance_authorized_user(
                    interaction.user
                ),
                channel_id=channel_id_int,
            )
            await _send_interaction_response(interaction, "\n".join(actions))
            return

        if parsed.kind == "chat":
            await _send_interaction_response(
                interaction,
                "質問は通常メッセージで `/ai <query>` を送信してください。",
                ephemeral=True,
            )
            return

    @client.event
    @ingress
    async def on_message(message: discord.Message) -> None:
        nonlocal indexing_job, evaluating_job
        if message.author == client.user:
            return
        if getattr(message.author, "bot", False):
            return

        content = (message.content or "").strip()
        special_channel_mode = _is_special_channel_invocation(message)
        parsed = parse_message_command(
            content=content,
            prefix=command_prefix,
            index_command_prefix=index_command_prefix,
            heavy_prefix=heavy_command_prefix,
            is_special_channel=special_channel_mode,
            is_direct_message=getattr(message, "guild", None) is None,
            bot_mention_prefixes=_bot_mention_prefixes(),
        )

        if parsed.kind == "build_index":
            if not _is_maintenance_authorized(message):
                await message.channel.send("このコマンドを実行する権限がありません。")
                return
            if indexing_in_progress or (
                indexing_job is not None and indexing_job.is_running
            ):
                await message.channel.send("インデックス更新は既に実行中です。")
                return
            job = ManagedDiscordJob(
                kind="index",
                cancellation=CancellationToken(),
            )
            job.task = spawn(
                _run_build_index_job(
                    job=job,
                    channel=message.channel,
                    history_query=content,
                )
            )
            indexing_job = job
            return

        if parsed.kind == "eval":
            if not _is_maintenance_authorized(message):
                await message.channel.send("このコマンドを実行する権限がありません。")
                return
            if evaluating_job is not None and evaluating_job.is_running:
                await message.channel.send("評価は既に実行中です。")
                return
            job = ManagedDiscordJob(
                kind="eval",
                cancellation=CancellationToken(),
            )
            job.task = spawn(
                _run_eval_job(job=job, channel=message.channel)
            )
            evaluating_job = job
            return

        if parsed.kind == "stop":
            channel_id = int(message.channel.id)
            actions = _request_stop_actions(
                requester_user_id=_question_user_id(message),
                maintenance_authorized=_is_maintenance_authorized(message),
                channel_id=channel_id,
            )
            await message.channel.send("\n".join(actions))
            return

        query = parsed.payload if parsed.kind == "chat" else ""
        explicit_fast = bool(parsed.force_fast_mode)
        explicit_heavy = bool(parsed.force_heavy_mode)
        if not query and not (explicit_fast and explicit_heavy):
            return
        access_context = build_discord_access_context(
            message,
            admin_user_ids=context.config.security.maintenance_command_author_ids,
        )
        if not is_discord_chat_access_allowed(
            access_context,
            question_guild_ids=(
                context.config.security.discord_question_guild_allow_list
            ),
        ):
            await message.channel.send("この場所からチャットを利用する権限がありません。")
            return
        if indexing_in_progress or (
            indexing_job is not None and indexing_job.is_running
        ):
            await message.channel.send(_indexing_blocked_message())
            return
        if (
            context.config.app.max_input_characters > 0
            and len(query) > context.config.app.max_input_characters
        ):
            await message.channel.send(
                f"入力できる最大文字数を超えています。（{context.config.app.max_input_characters}）以下で入力してください。"
            )
            return
        channel_id = int(message.channel.id)
        existing = channel_generation_jobs.get(channel_id)
        if existing is not None and existing.is_running:
            await message.channel.send(
                "回答生成は既に実行中です。中止する場合は /ai stop を実行してください。"
            )
            return

        routing_history_override: list[tuple[str, str, list[str]]] | None = None
        generation_history_override: list[tuple[str, str, list[str]]] | None = None
        force_disable_additional_memory = False
        append_sources_to_response = True
        extra_mode_instruction: str | None = None
        if not special_channel_mode:
            history = await _collect_special_channel_history(message)
            routing_history_override = history
            generation_history_override = history
            force_disable_additional_memory = False
            append_sources_to_response = False
            extra_mode_instruction = context.config.rag.history.special_channel_custom_instruction
            logger.info(
                "Non-special channel mode override applied. channel=%s turns=%s",
                getattr(message.channel, "name", ""),
                len(history),
            )

        job = ManagedDiscordJob(
            kind="chat",
            cancellation=CancellationToken(),
            owner_user_id=access_context.user_id,
            channel_id=channel_id,
        )
        job.task = spawn(
            _run_chat(
                job=job,
                message=message,
                query=query,
                access_context=access_context,
                force_fast_mode=explicit_fast,
                force_heavy_mode=explicit_heavy,
                routing_history_override=routing_history_override,
                generation_history_override=generation_history_override,
                append_sources_to_response=append_sources_to_response,
                force_disable_additional_memory=force_disable_additional_memory,
                extra_mode_instruction=extra_mode_instruction,
            )
        )
        channel_generation_jobs[channel_id] = job

    try:
        token = context.config.integrations.discord.bot_token
        if managed is None:
            client.run(token, log_handler=None)
        else:
            asyncio.run(managed.serve(client, token))
    finally:
        close_context = getattr(context, "close", None)
        if callable(close_context):
            close_context()


if __name__ == "__main__":
    main()
