"""One bounded search runtime behind the existing Discord frontend's socket."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import json
import logging
from pathlib import Path
import select
import socket
import socketserver
import threading
import time

from dotenv import load_dotenv

from kumc_agent.config.load import load_runtime_config
from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.frontends.discord.canary import CanaryChatEntry, active, load_settings, matches_target
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.usecases.chat.entry import ChatEntryRequest
from kumc_agent.usecases.eval.native_budget_transport import NativeBudgetTransport
from kumc_agent.utils.evaluation_budget import EvaluationBudget, EvaluationHalted, evaluation_budget_scope
from kumc_agent.utils.reference_time import parse_reference_time


class CanaryService:
    def __init__(self, runtime, *, base: Path, budget: EvaluationBudget):
        self.runtime, self.base, self.budget = runtime, base, budget
        self.settings_path = base / "configs/ops/search_canary.yaml"
        settings = load_settings(self.settings_path)
        self.state_path = base / settings["state_file"]
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                      else {"started": 0, "completed": 0, "failed": 0, "cancelled": 0})
        self.answer_path = base / "logs/canary_answers.jsonl"
        self.answer_path.parent.mkdir(parents=True, exist_ok=True)

    def save_state(self):
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, ensure_ascii=False))
        temporary.chmod(0o600)
        temporary.replace(self.state_path)

    def stop(self, reason: str):
        settings = load_settings(self.settings_path)
        path = self.base / settings["stop_file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(reason + "\n")
        path.chmod(0o600)

    def execute(self, payload: dict, cancel: CancellationToken):
        settings = load_settings(self.settings_path)
        access = AccessContext.from_mapping(payload.get("access_context"))
        if not matches_target(settings, access):
            return CanaryChatEntry.unavailable("outside_target")
        if not self.lock.acquire(blocking=False):
            return CanaryChatEntry.unavailable("busy")
        started = time.monotonic()
        admitted = False
        try:
            cancel.raise_if_cancelled()
            if not active(settings, self.base):
                return CanaryChatEntry.unavailable("disabled_or_expired")
            self.budget.check()
            if self.state["started"] >= int(settings["max_requests"]):
                self.stop("request_limit")
                return CanaryChatEntry.unavailable("request_limit")
            query = payload.get("query")
            if not isinstance(query, str) or not query.strip():
                return CanaryChatEntry.unavailable("empty_query")
            self.state["started"] += 1
            self.save_state()
            admitted = True
            # The identity is supplied only by the existing authenticated frontend.
            # Neither caller-supplied history keys nor old history are imported.
            scope = (f"{settings['history_namespace']}:guild:{access.guild_id}:"
                     f"channel:{access.channel_id}:user:{access.user_id}")
            answer = self.runtime.chat_entry.execute(ChatEntryRequest(
                query=query, access_context=access, history_scope=scope,
                question_time=parse_reference_time(payload["question_time"]),
                question_author=payload.get("question_author"),
                force_fast_mode=payload.get("force_fast_mode") is True,
                force_heavy_mode=payload.get("force_heavy_mode") is True,
                force_disable_additional_memory=payload.get("force_disable_additional_memory") is True,
                append_sources_to_response=payload.get("append_sources_to_response", True) is True,
                extra_mode_instruction=payload.get("extra_mode_instruction"),
                cancel_token=cancel,
            ))
            cancel.raise_if_cancelled()
            self.budget.check()
            if answer.metadata.get("openclaw_fallback"):
                raise RuntimeError("native_route_fell_back")
            if not active(load_settings(self.settings_path), self.base):
                raise OperationCancelled("Canary disabled before delivery")
            answer = replace(answer, metadata={**answer.metadata, "search_canary": settings["history_namespace"],
                                              "canary_request_id": payload["request_id"]})
            with self.answer_path.open("a") as output:
                output.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(),
                    "request_id": payload["request_id"], "query": query,
                    "elapsed_seconds": time.monotonic() - started, "answer": asdict(answer)},
                    ensure_ascii=False) + "\n")
            self.answer_path.chmod(0o600)
            self.state["completed"] += 1
            return answer
        except EvaluationHalted:
            self.stop("budget_stopped")
            if admitted:
                self.state["failed"] += 1
            return CanaryChatEntry.unavailable("budget_stopped")
        except OperationCancelled:
            if admitted:
                self.state["cancelled"] += 1
            raise
        except Exception:
            if admitted:
                self.state["failed"] += 1
            self.stop("runtime_error")
            logging.exception("Canary request stopped")
            return CanaryChatEntry.unavailable("runtime_error")
        finally:
            self.state["last_elapsed_seconds"] = round(time.monotonic() - started, 3)
            self.save_state()
            self.lock.release()


class CanaryServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    block_on_close = True
    request_queue_size = 4

    def __init__(self, path: str, service: CanaryService):
        self.service = service
        self.handlers = threading.BoundedSemaphore(4)
        super().__init__(path, CanaryHandler)
        Path(path).chmod(0o600)

    def process_request(self, request, client_address):
        if not self.handlers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.handlers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.handlers.release()


class CanaryHandler(socketserver.StreamRequestHandler):
    def handle(self):
        service = self.server.service
        settings = load_settings(service.settings_path)
        self.connection.settimeout(5)
        raw = self.rfile.readline(int(settings["max_request_bytes"]) + 1)
        if not raw.endswith(b"\n") or len(raw) > int(settings["max_request_bytes"]):
            return
        payload = json.loads(raw)
        request_id = payload.get("request_id", "")
        if not isinstance(request_id, str) or len(request_id) != 32:
            return
        cancel = CancellationToken()
        finished = threading.Event()
        deadline = time.monotonic() + float(settings["timeout_seconds"])

        def monitor():
            while not finished.wait(0.1):
                try:
                    if time.monotonic() > deadline or not active(load_settings(service.settings_path), service.base):
                        cancel.cancel()
                        return
                    ready, _, _ = select.select([self.connection], [], [], 0)
                    if ready and not self.connection.recv(1, socket.MSG_PEEK):
                        cancel.cancel()
                        return
                except Exception:
                    cancel.cancel()
                    return

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            answer = service.execute(payload, cancel)
            cancel.raise_if_cancelled()
            self.wfile.write(json.dumps({"request_id": request_id, "answer": asdict(answer)},
                                        ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()
        except (OperationCancelled, BrokenPipeError, ConnectionResetError):
            pass
        finally:
            finished.set()
            watcher.join(timeout=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--credentials-from", type=Path, required=True)
    parser.add_argument("--budget-ledger", type=Path, required=True)
    args = parser.parse_args()
    base = args.base_dir.resolve()
    if base == args.credentials_from.resolve().parent:
        parser.error("Canary requires a separate runtime directory")
    load_dotenv(args.credentials_from, override=False)
    config = load_runtime_config(base_dir=base)
    if not config.integrations.openclaw.enabled:
        parser.error("Canary requires native OpenClaw")
    profiles = (config.rag.generation.rag, config.rag.generation.no_rag, config.rag.generation.refusal)
    if any(p.provider != "openai" or p.openai_model != "gpt-6-luna" for p in profiles):
        parser.error("Canary requires Luna generation")
    if (config.rag.routing.provider != "openai" or config.rag.routing.openai_model != "gpt-6-luna"
            or config.heavy.rag.openai_model != "gpt-6-luna"
            or config.heavy.openclaw_model != "openai/gpt-6-luna"
            or config.integrations.openclaw.model != "openai/gpt-6-luna"):
        parser.error("Canary requires Luna for every OpenAI route")
    settings = load_settings(base / "configs/ops/search_canary.yaml")
    socket_path = base / settings["socket_path"]
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    lock = (socket_path.parent / "server.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if socket_path.exists():
        socket_path.unlink()  # No other worker holds the exclusive lock.
    (base / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=base / "logs/canary_execution.log", level=logging.INFO)
    budget = EvaluationBudget(base / "configs/eval/search_quality_budget.yaml", args.budget_ledger)
    with ExitStack() as stack:
        stack.enter_context(evaluation_budget_scope(budget))
        stack.enter_context(NativeBudgetTransport(budget, base / "configs/eval/search_quality_native_budget.yaml",
                                                 config.integrations.openai_api_key))
        runtime = build_runtime_context(base_dir=base)
        stack.callback(runtime.close)
        service = CanaryService(runtime, base=base, budget=budget)
        server = stack.enter_context(CanaryServer(str(socket_path), service))
        print("CANARY_READY", flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        finally:
            socket_path.unlink(missing_ok=True)
            lock.close()


if __name__ == "__main__":
    main()
