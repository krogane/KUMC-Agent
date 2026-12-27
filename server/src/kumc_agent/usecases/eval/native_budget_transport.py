"""Loopback-only spending guard for the isolated OpenClaw subprocess.

Node receives a disposable fake provider key. Bypassing the fetch hook therefore
cannot create billable requests. The actual key stays in this authenticated
proxy, which forwards only bounded Responses requests to api.openai.com.
"""
from __future__ import annotations

from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading

import httpx
import yaml

from kumc_agent.utils.evaluation_budget import EvaluationBudget, EvaluationHalted, text_token_ceiling


def bounded_request(payload: dict, config: dict) -> tuple[dict, int, str]:
    if payload.get("model") != config["model"]:
        raise EvaluationHalted("native_unapproved_model")
    tools = payload.get("tools", [])
    if any(t.get("type") not in {"function", "web_search", "web_search_preview"} for t in tools):
        raise EvaluationHalted("native_unpriced_tool")
    if any(t.get("type") == "function" and t.get("name") not in {"kumc_rag_query", "web_search"} for t in tools):
        raise EvaluationHalted("native_unapproved_function")
    if payload.get("previous_response_id") or payload.get("conversation") or payload.get("background"):
        raise EvaluationHalted("native_implicit_context_not_budgeted")
    bounded = {**payload, "max_output_tokens": min(int(payload.get("max_output_tokens") or config["max_output_tokens"]),
                                                   config["max_output_tokens"]),
               "max_tool_calls": config["max_tool_calls"], "service_tier": "default", "store": False}
    if isinstance(bounded.get("reasoning"), dict):
        bounded["reasoning"] = {**bounded["reasoning"], "mode": "standard"}
    # Built-in search can add invisible input; reserve the model's entire input
    # allowance in that case, then reconcile from terminal response usage.
    web = any(t["type"].startswith("web_search") for t in tools)
    input_ceiling = text_token_ceiling(bounded)
    if input_ceiling > config["max_input_tokens"]:
        raise EvaluationHalted("native_context_too_large")
    if web:
        input_ceiling = config["max_input_tokens"] * (config["max_tool_calls"] + 1)
    extra = str(Decimal(config["web_search_call_usd"]) * config["max_tool_calls"]) if web else "0"
    return bounded, input_ceiling, extra


class NativeBudgetTransport:
    def __init__(self, budget: EvaluationBudget, config_path: Path, api_key: str):
        self.budget = budget
        self.config = yaml.safe_load(config_path.read_text())
        self.api_key = api_key
        self.token = "sk-eval-" + secrets.token_hex(24)
        self.hook = Path(__file__).with_name("native_budget_hook.mjs")
        self.requests = 0

    def environment(self, original: dict) -> dict:
        env = dict(original)
        for key in ("OPENAI_API_KEY", "KUMC_OPENAI_API_KEY"):
            env[key] = self.token
        for key in ("GEMINI_API_KEY", "KUMC_GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
            env.pop(key, None)
        env["KUMC_EVAL_OPENAI_PROXY"] = self.url
        env["NODE_OPTIONS"] = (env.get("NODE_OPTIONS", "") + " --import " + json.dumps(str(self.hook))).strip()
        return env

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # No headers, request bodies, URLs or credentials in logs.

            def do_POST(self):
                reservation = None
                headers_sent = False
                try:
                    owner.budget.check()
                    if self.path != "/responses" or self.headers.get("Authorization") != "Bearer " + owner.token:
                        self.send_error(403)
                        return
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= owner.config["max_request_bytes"]:
                        raise EvaluationHalted("native_invalid_request_size")
                    payload = json.loads(self.rfile.read(length))
                    request, tokens, extra = bounded_request(payload, owner.config)
                    reservation = owner.budget.reserve("openai", request["model"], tokens,
                                                       request["max_output_tokens"], extra_usd=extra)
                    owner.requests += 1
                    with httpx.Client(timeout=owner.config["timeout_seconds"], trust_env=False) as client:
                        with client.stream("POST", "https://api.openai.com/v1/responses", json=request,
                                           headers={"Authorization": "Bearer " + owner.api_key}) as response:
                            response.raise_for_status()
                            self.send_response(response.status_code)
                            self.send_header("Content-Type", response.headers.get("content-type", "application/json"))
                            self.send_header("Connection", "close")
                            self.end_headers()
                            headers_sent = True
                            if request.get("stream"):
                                for line in response.iter_lines():
                                    if line.startswith("data: ") and line[6:] != "[DONE]":
                                        event = json.loads(line[6:])
                                        if event.get("type") in {"response.completed", "response.incomplete", "response.failed"}:
                                            self.account(event.get("response", {}), reservation)
                                    self.wfile.write((line + "\n").encode())
                                    self.wfile.flush()
                            else:
                                content = response.read()
                                self.account(json.loads(content), reservation)
                                self.wfile.write(content)
                    if not reservation.finished:
                        reservation.finish()
                except Exception as exc:
                    if reservation:
                        reservation.fail(exc)
                    else:
                        owner.budget.stop("native_transport:" + type(exc).__name__)
                    if not headers_sent:
                        self.send_error(502, "Evaluation transport stopped")
                finally:
                    self.close_connection = True

            @staticmethod
            def account(response, reservation):
                usage = response.get("usage") or {}
                reservation.finish(usage.get("input_tokens"), usage.get("output_tokens"))
                if response.get("status") in {"incomplete", "failed"}:
                    raise EvaluationHalted("native_incomplete_response")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/responses"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.budget.native_transport = self
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.budget.native_transport = None
