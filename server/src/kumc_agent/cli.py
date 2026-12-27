from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

from kumc_agent.infra.openclaw.progress import (
    emit_rag_progress,
    rag_direct_answer_enabled,
    rag_direct_answer_requested,
)
from kumc_agent.infra.openclaw.rag_worker_protocol import (
    RagWorkerClientError,
    rag_use_original_query_requested,
    request_rag_worker_from_env,
)

if TYPE_CHECKING:
    from kumc_agent.domain.models.answer import Answer
    from kumc_agent.domain.models.retrieval import AccessContext

logger = logging.getLogger(__name__)
_DIRECT_ANSWER_HANDOFF_GRACE_SECONDS = 1.0


class _RagAnswerProgressStreamer:
    def __init__(self) -> None:
        self._last_text = ""

    def __call__(self, text: str) -> None:
        normalized = str(text or "")
        if not normalized or normalized == self._last_text:
            return
        if normalized.startswith(self._last_text):
            emit_rag_progress(
                "rag_answer_delta",
                text=normalized[len(self._last_text) :],
            )
        else:
            emit_rag_progress("rag_answer_snapshot", text=normalized)
        self._last_text = normalized


def _publish_rag_tool_result(
    payload: dict[str, object],
    *,
    direct_answer: bool,
) -> None:
    if direct_answer:
        emit_rag_progress(
            "rag_completed",
            direct_answer=True,
            payload=payload,
        )
        # Give the broker a bounded window to terminate this OpenClaw turn before
        # the exec tool receives a result and starts an answer-confirmation pass.
        # Printing afterwards preserves the ordinary tool-loop fallback if the
        # broker cannot complete the direct handoff.
        time.sleep(_DIRECT_ANSWER_HANDOFF_GRACE_SECONDS)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
        return
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    emit_rag_progress("rag_completed")


def build_runtime_context():  # noqa: ANN201
    from kumc_agent.runtime.container import build_runtime_context as build

    return build()


def configure_logging(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
    from kumc_agent.utils.logging import configure_logging as configure

    configure(*args, **kwargs)


def default_execution_log_path(*args, **kwargs):  # noqa: ANN002, ANN003, ANN201
    from kumc_agent.utils.logging import default_execution_log_path as resolve

    return resolve(*args, **kwargs)


def _openclaw_access_context_from_env(
    *,
    admin_user_ids: list[int],
) -> AccessContext:
    from kumc_agent.domain.models.retrieval import AccessContext
    from kumc_agent.infra.openclaw.access_proof import (
        ACCESS_CONTEXT_SIGNING_KEY_ENV,
        RAG_ACCESS_CONTEXT_ENV,
        RAG_ACCESS_CONTEXT_PROOF_ENV,
        verify_access_context_proof,
    )

    raw = str(os.getenv(RAG_ACCESS_CONTEXT_ENV) or "").strip()
    if not raw:
        return AccessContext()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning(
            "OpenClaw RAG access context is not valid JSON; denying protected sources."
        )
        return AccessContext()
    if not isinstance(payload, dict):
        return AccessContext()
    signing_key = str(os.getenv(ACCESS_CONTEXT_SIGNING_KEY_ENV) or "")
    proof = str(os.getenv(RAG_ACCESS_CONTEXT_PROOF_ENV) or "")
    if not verify_access_context_proof(
        payload,
        signing_key=signing_key,
        proof=proof,
    ):
        logger.warning(
            "OpenClaw RAG access context proof is missing or invalid; "
            "denying protected sources."
        )
        return AccessContext()
    access = AccessContext.from_mapping(payload)
    configured_admins = {str(value) for value in admin_user_ids}
    verified_admin = bool(
        access.is_admin
        and access.user_id
        and access.user_id in configured_admins
    )
    return replace(access, is_admin=verified_admin)


def _build_tool_rag_payload(answer: Answer) -> dict[str, object]:
    from kumc_agent.infra.openclaw.rag_worker import build_rag_tool_payload

    return build_rag_tool_payload(answer)


def _run_rag_worker_tool_from_env() -> None:
    use_original_query = rag_use_original_query_requested()
    tool_query = (
        ""
        if use_original_query
        else str(os.getenv("KUMC_OPENCLAW_RAG_QUERY") or "")
    )
    direct_answer = bool(
        rag_direct_answer_requested()
        or (use_original_query and rag_direct_answer_enabled())
    )
    logger.info("Calling persistent local RAG worker. query_length=%d", len(tool_query))
    emit_rag_progress("rag_started")
    try:
        worker_kwargs: dict[str, object] = {}
        if use_original_query:
            worker_kwargs["use_original_query"] = True
        if direct_answer:
            worker_kwargs["direct_answer"] = True
        payload = request_rag_worker_from_env(
            tool_query,
            **worker_kwargs,
        )
    except RagWorkerClientError as exc:
        logger.error("Persistent local RAG worker failed. code=%s", exc.code)
        raise SystemExit(f"RAG worker failed: {exc.code}") from exc
    _publish_rag_tool_result(payload, direct_answer=direct_answer)
    logger.info("Persistent local RAG worker completed")


def _build_parser() -> argparse.ArgumentParser:
    from kumc_agent.features.indexing.service import INDEX_BUILD_STAGE_NAMES

    parser = argparse.ArgumentParser(prog="kumc-agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("repl", help="Run console REPL")

    chat_parser = subparsers.add_parser("chat", help="Run one chat query")
    chat_parser.add_argument("--query", required=True)
    chat_parser.add_argument("--heavy", action="store_true")

    tool_parser = subparsers.add_parser("tool", help="Tool bridge commands")
    tool_sub = tool_parser.add_subparsers(dest="tool_command", required=True)
    tool_rag_parser = tool_sub.add_parser("rag", help="Run local RAG tool payload")
    tool_rag_query = tool_rag_parser.add_mutually_exclusive_group(required=True)
    tool_rag_query.add_argument("--query")
    tool_rag_query.add_argument("--query-from-env", action="store_true")
    tool_rag_parser.add_argument("--question-author", default=None)
    tool_rag_parser.add_argument("--history-scope", default=None)
    tool_rag_parser.add_argument("--force-fast-mode", action="store_true")
    tool_rag_worker_parser = tool_sub.add_parser(
        "rag-worker",
        help="Call the persistent RAG worker without runtime bootstrap",
    )
    tool_rag_worker_parser.add_argument(
        "--query-from-env",
        action="store_true",
        required=True,
    )

    index_parser = subparsers.add_parser("index", help="Index operations")
    index_sub = index_parser.add_subparsers(dest="index_command", required=True)
    build_parser = index_sub.add_parser("build")
    build_parser.add_argument("--no-refresh-sources", action="store_true")
    build_parser.add_argument("--full-rebuild", action="store_true")
    build_parser.add_argument(
        "--stage",
        action="append",
        dest="stages",
        choices=sorted(INDEX_BUILD_STAGE_NAMES),
        default=None,
    )
    update_parser = index_sub.add_parser("update")
    update_parser.add_argument("--no-refresh-sources", action="store_true")
    update_parser.add_argument("--full-rebuild", action="store_true")
    update_parser.add_argument("--stage", action="append", dest="stages", default=None)
    index_sub.add_parser("rollback")

    eval_parser = subparsers.add_parser("eval", help="Evaluation operations")
    eval_sub = eval_parser.add_subparsers(dest="eval_command", required=True)
    ragas_parser = eval_sub.add_parser("ragas")
    ragas_parser.add_argument("--eval-file", type=Path, default=None)
    ragas_parser.add_argument("--limit", type=int, default=None)
    ragas_parser.add_argument("--result-path", type=Path, default=None)
    ragas_parser.add_argument("--ragas-batch-size", type=int, default=None)
    ragas_parser.add_argument("--ragas-max-workers", type=int, default=None)
    ragas_parser.add_argument("--ragas-timeout-seconds", type=float, default=None)
    ragas_parser.add_argument("--ragas-max-retries", type=int, default=None)
    ragas_parser.add_argument("--answer-cache-path", type=Path, default=None)
    ragas_parser.add_argument("--disable-answer-cache", action="store_true")
    ragas_parser.add_argument("--refresh-answer-cache", action="store_true")
    ragas_parser.add_argument("--disable-history-for-eval", action="store_true")

    subparsers.add_parser("discord", help="Run Discord frontend")
    subparsers.add_parser("http", help="Run HTTP stub frontend")

    return parser


def _validate_index_arguments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    if args.command != "index":
        return
    if (
        args.index_command == "build"
        and bool(args.full_rebuild)
        and args.stages
    ):
        parser.error(
            "index build --full-rebuild cannot be combined with --stage; "
            "run a full build without --stage"
        )
    if args.index_command != "update":
        return
    if bool(args.full_rebuild):
        parser.error(
            "index update --full-rebuild is not supported; "
            "use index build --full-rebuild"
        )
    if args.stages:
        parser.error(
            "index update --stage is not supported; use index build --stage"
        )


def _is_rag_worker_cli_invocation(arguments: list[str]) -> bool:
    return arguments == ["tool", "rag-worker", "--query-from-env"]


def main() -> None:
    # This exact command is deliberately handled before parser/runtime imports. It is
    # a fail-closed socket client and must never fall through to the legacy cold path.
    if _is_rag_worker_cli_invocation(sys.argv[1:]):
        _run_rag_worker_tool_from_env()
        return

    parser = _build_parser()
    args = parser.parse_args()
    _validate_index_arguments(parser, args)

    if args.command == "tool" and args.tool_command == "rag-worker":
        _run_rag_worker_tool_from_env()
        return

    if args.command == "discord":
        from kumc_agent.frontends.discord.app import main as run_discord

        run_discord()
        return

    if args.command == "http":
        from kumc_agent.frontends.http.app import main as run_http

        run_http()
        return

    context = build_runtime_context()
    configure_logging(
        context.config.app.log_level,
        file_path=default_execution_log_path(base_dir=context.config.base_dir),
    )
    logger.info("CLI command started: %s", args.command)

    if args.command == "repl":
        from kumc_agent.frontends.console.repl import run_repl

        logger.info("Starting REPL session")
        run_repl(context)
        return

    if args.command == "chat":
        from kumc_agent.domain.models.retrieval import AccessContext
        from kumc_agent.usecases.chat.entry import ChatEntryRequest

        logger.info("Running chat query. length=%d", len(args.query or ""))
        answer = context.chat_entry.execute(
            ChatEntryRequest(
                query=args.query,
                access_context=AccessContext.trusted_local(principal="local-chat"),
                force_heavy_mode=bool(args.heavy),
            )
        )
        print(answer.text)
        logger.info("Chat query completed")
        return

    if args.command == "tool" and args.tool_command == "rag":
        from kumc_agent.domain.models.retrieval import AccessContext
        from kumc_agent.usecases.chat.answer import ChatRequest

        if args.query_from_env:
            tool_query = str(os.getenv("KUMC_OPENCLAW_RAG_QUERY") or "")
            question_author = str(
                os.getenv("KUMC_OPENCLAW_RAG_QUESTION_AUTHOR") or ""
            ).strip() or None
            history_scope = str(
                os.getenv("KUMC_OPENCLAW_RAG_HISTORY_SCOPE") or ""
            ).strip() or None
            env_force_fast_mode = str(
                os.getenv("KUMC_OPENCLAW_RAG_FORCE_FAST_MODE") or ""
            ).strip().lower() in {"1", "true", "yes", "on"}
            access_context = _openclaw_access_context_from_env(
                admin_user_ids=context.config.security.maintenance_command_author_ids,
            )
        else:
            tool_query = str(args.query or "")
            question_author = args.question_author
            history_scope = args.history_scope
            env_force_fast_mode = False
            access_context = AccessContext.trusted_local(principal="local-rag-tool")
        logger.info("Running local RAG tool. query_length=%d", len(tool_query))
        direct_answer = bool(
            args.query_from_env and rag_direct_answer_requested()
        )
        answer_streamer = _RagAnswerProgressStreamer() if direct_answer else None
        emit_rag_progress("rag_started")
        answer = context.chat_answer.execute(
            ChatRequest(
                query=tool_query,
                access_context=access_context,
                question_author=question_author,
                history_scope=history_scope,
                force_fast_mode=bool(args.force_fast_mode or env_force_fast_mode),
                disable_history=True,
                routing_history_override=[],
                generation_history_override=[],
                force_disable_additional_memory=True,
                append_sources_to_response=False,
                answer_stream_callback=answer_streamer,
            )
        )
        payload = _build_tool_rag_payload(answer)
        if answer_streamer is not None:
            answer_streamer(answer.text)
        _publish_rag_tool_result(payload, direct_answer=direct_answer)
        logger.info("Local RAG tool completed")
        return

    if args.command == "index":
        from kumc_agent.usecases.indexing.build import BuildIndexRequest
        from kumc_agent.usecases.indexing.update import UpdateIndexRequest

        if args.index_command == "build":
            logger.info("Running index build")
            result = context.build_index.execute(
                BuildIndexRequest(
                    refresh_sources=not args.no_refresh_sources,
                    full_rebuild=bool(args.full_rebuild),
                    stage_selection=tuple(args.stages or ()) or None,
                )
            )
        elif args.index_command == "update":
            logger.info("Running index update")
            result = context.update_index.execute(
                UpdateIndexRequest(
                    refresh_sources=not args.no_refresh_sources,
                )
            )
        else:
            logger.info("Rolling index back to previous snapshot")
            rollback = context.rollback_index.execute()
            print(
                json.dumps(
                    {
                        "snapshot_id": rollback.snapshot_id,
                        "rolled_back_from_snapshot_id": (
                            rollback.rolled_back_from_snapshot_id
                        ),
                        "index_dir": str(rollback.index_dir),
                        "manifest_path": str(rollback.manifest_path or ""),
                    },
                    ensure_ascii=False,
                )
            )
            return
        logger.info(
            "Index command completed. loaded_sources=%d documents=%d chunks=%d",
            result.loaded_sources,
            result.documents,
            result.chunks,
        )
        print(
            json.dumps(
                {
                    "loaded_sources": result.loaded_sources,
                    "documents": result.documents,
                    "chunks": result.chunks,
                    "index_dir": str(result.index_dir),
                    "snapshot_id": result.snapshot_id,
                    "previous_snapshot_id": result.previous_snapshot_id,
                    "manifest_path": str(result.manifest_path or ""),
                    "validation": result.validation or {},
                    "operation": result.operation,
                    "status": result.status,
                    "published": result.published,
                    "skip_reason": result.skip_reason,
                    "source_manifest_hash": result.source_manifest_hash,
                    "change_summary": result.change_summary or {},
                    "embedding": result.embedding or {},
                    "metadata": result.metadata or {},
                },
                ensure_ascii=False,
            )
        )
        return

    if args.command == "eval" and args.eval_command == "ragas":
        from kumc_agent.usecases.eval.ragas import EvaluateRagasRequest

        eval_file = (
            args.eval_file
            if args.eval_file is not None
            else context.config.app.eval_dir / "ragas.jsonl"
        )
        logger.info("Running ragas eval. eval_file=%s", eval_file)
        result = context.eval_ragas.execute(
            EvaluateRagasRequest(
                eval_file=eval_file,
                limit=args.limit,
                result_path=args.result_path,
                ragas_batch_size=args.ragas_batch_size,
                ragas_max_workers=args.ragas_max_workers,
                ragas_timeout_seconds=args.ragas_timeout_seconds,
                ragas_max_retries=args.ragas_max_retries,
                answer_cache_path=args.answer_cache_path,
                answer_cache_enabled=False if args.disable_answer_cache else None,
                refresh_answer_cache=bool(args.refresh_answer_cache),
                disable_history_for_eval=True if args.disable_history_for_eval else None,
            )
        )
        logger.info(
            "Ragas eval completed. total=%d exact_match=%.3f token_overlap=%.3f "
            "metrics=%s metadata=%s",
            result.total,
            result.exact_match,
            result.token_overlap,
            result.ragas_metrics,
            result.ragas_metadata,
        )
        print(
            json.dumps(
                {
                    "total": result.total,
                    "exact_match": result.exact_match,
                    "token_overlap": result.token_overlap,
                    "ragas_metrics": result.ragas_metrics,
                    "ragas_metadata": result.ragas_metadata,
                },
                ensure_ascii=False,
            )
        )
        return


if __name__ == "__main__":
    main()
