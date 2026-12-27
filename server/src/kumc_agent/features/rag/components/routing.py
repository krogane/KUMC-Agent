from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import json
import logging
from pathlib import Path
from typing import Sequence
from zoneinfo import ZoneInfo
from kumc_agent.utils.reference_time import reference_now

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.domain.models.discord_state import DiscordStateQuery, discord_query_schema
from kumc_agent.infra.llm.gemini_rate_limit import wait_for_gemini_rate_limit
from kumc_agent.infra.llm.openai_responses import (
    generate_openai_response,
    normalize_reasoning_effort,
)

logger = logging.getLogger(__name__)

ChatHistoryEntry = tuple[str, str, Sequence[str]]

_TARGET_MODEL_VALUES = {"rag", "material_search", "refusal"}
_RECENCY_VALUES = {"off", "soft", "hard"}
_ROUTING_BOOL_FIELDS = ("use_additional_memory",)
_ROUTING_FIELDS = (
    "target_model",
    "material_names",
    *_ROUTING_BOOL_FIELDS,
    "recency_mode",
)

_DEFAULT_ROUTING_SYSTEM_PROMPT = (
    "あなたは、厳格なルーティング判定エンジンです。\n"
    "与えられる質問は、京大マインクラフト同好会KUMCという大学サークルのアシスタントボットに向けられた質問です。サークル情報も参考に、以下の全フィールドを1回で判定してください。JSONのみを返してください。Markdownや説明文は出力しないでください。\n\n"
    "## フィールド一覧:\n"
    "- target_model: rag | material_search | refusal\n"
    "- material_names: string[] (max {material_search_max_names})\n"
    "- recency_mode: off | soft | hard\n"
    "- use_additional_memory: bool\n\n"
    "## 各フィールド・選択肢の説明:\n"
    "- target_model(refusal): 住所・電話番号・パスワード・口座情報などの機微な個人情報、機密情報、認証情報の開示・推測を求める場合はrefusal。氏名・ハンドルネーム・担当名だけ、または共有済みの通常の参加手順やゲーム接続用ポートだけを理由に拒否しない。情報へのアクセスは後段のACLで制限する。未共有の管理用接続先や機密設定の推測は拒否する。\n"
    "- target_model(rag): refusal と material_search のいずれにも該当しない場合は target_model=rag とする。\n"
    "- target_model(material_search): refusal に該当せず、質問が特定の資料名に言及している場合は target_model=material_search とし、material_names に資料名を最大 {material_search_max_names} 件入れる。資料名を抽出できない場合は material_names=[] のまま返す。\n"
    "- recency_mode: 最新情報の重視度。通常は soft。最新の情報が重要な質問は hard。時系列を考慮しなくても良い・過去の資料・出来事について質問している場合は off。\n"
    "- use_additional_memory: 回答に追加のチャット履歴があると望ましい場合（例: 指示語が含まれる・文脈が曖昧・過去のチャットに関連する）は true とする。\n\n"
    "## 整合性ルール:\n"
    "- target_model=refusal の場合、material_names=[]、use_additional_memory=false、recency_mode=off とする。\n"
    "- target_model!=material_search の場合、material_names=[] とする。\n\n"
    "## サークル情報\n"
    "- 主な活動内容: 週1回（土曜20:00〜）のオンライン例会・メンバー同士のマルチプレイ（サバイバルやHypixelなど）・マップ制作（京大RPGやミニゲーム）・Minecraftサーバー運営・NFなどのイベント出展・新歓の開催・外部団体とのコラボ（コラボ先はStardy・エンドラRTA軍団・メンバーAなど）・対面でのご飯会・プログラミング関連（AtCoderやハッカソンへの参加）\n\n"
    "## 現在の日付\n"
    "{today_label}"
)


class QueryRouter:
    def __init__(
        self,
        *,
        routing_enabled: bool,
        provider: str,
        gemini_model: str,
        llama_model_path: str,
        prompt_name: str = "routing",
        temperature: float,
        max_new_tokens: int,
        log_enabled: bool,
        material_search_max_names: int,
        llm_threads: int,
        llm_gpu_layers: int,
        llm_ctx_size: int,
        gemini_api_key: str,
        gemini_requests_per_minute: int,
        openai_model: str = "gpt-6-luna",
        openai_api_key: str = "",
        reasoning_effort: str = "none",
        prompts_dir: Path | None = None,
    ) -> None:
        self._routing_enabled = routing_enabled
        self._provider = str(provider or "").strip()
        self._gemini_model = str(gemini_model or "").strip()
        self._llama_model_path = str(llama_model_path or "").strip()
        self._prompt_name = str(prompt_name or "routing").strip() or "routing"
        self._prompts_dir = prompts_dir
        self._temperature = temperature
        self._max_new_tokens = max_new_tokens
        self._log_enabled = log_enabled
        self._material_search_max_names = max(1, material_search_max_names)
        self._llm_threads = llm_threads
        self._llm_gpu_layers = llm_gpu_layers
        self._llm_ctx_size = llm_ctx_size
        self._gemini_api_key = gemini_api_key
        self._gemini_requests_per_minute = max(0, int(gemini_requests_per_minute))
        self._openai_model = str(openai_model or "").strip()
        self._openai_api_key = str(openai_api_key or "").strip()
        self._reasoning_effort = normalize_reasoning_effort(
            reasoning_effort,
            default="none",
        )
        self._routing_prompt_template_cache: dict[str, str] = {}

    def route(
        self,
        query: str,
        *,
        question_author: str | None = None,
        history: Sequence[ChatHistoryEntry] | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> RoutingDecision:
        self._raise_if_cancelled(cancel_token)
        if not self._routing_enabled:
            return self._default_decision()
        try:
            return self._route_with_llm(
                query=query,
                question_author=question_author,
                history=history,
                cancel_token=cancel_token,
            )
        except OperationCancelled:
            raise
        except Exception:
            logger.exception("Routing failed. Defaulting to RAG routing.")
            return self._default_decision()

    @staticmethod
    def _default_decision() -> RoutingDecision:
        return RoutingDecision(
            target_model="rag",
            recency_mode="off",
            material_names=[],
            use_additional_memory=False,
        )

    def _route_with_llm(
        self,
        *,
        query: str,
        question_author: str | None,
        history: Sequence[ChatHistoryEntry] | None,
        cancel_token: CancellationToken | None = None,
    ) -> RoutingDecision:
        self._raise_if_cancelled(cancel_token)
        raw = self._generate_routing_payload(
            query=query,
            question_author=question_author,
            history=history,
            cancel_token=cancel_token,
        )
        self._raise_if_cancelled(cancel_token)
        if self._log_enabled:
            logger.info("Routing raw output: %s", raw)
        decision = self._parse_routing_payload(raw)
        if decision is None:
            logger.warning("Routing payload could not be parsed. raw=%s", raw)
            return self._default_decision()
        if self._log_enabled:
            logger.info("Routing parsed output: %s", decision)
        return decision

    def _generate_routing_payload(
        self,
        *,
        query: str,
        question_author: str | None,
        history: Sequence[ChatHistoryEntry] | None,
        cancel_token: CancellationToken | None = None,
    ) -> str:
        self._raise_if_cancelled(cancel_token)
        provider = self._provider.lower().replace(".", "_")
        if provider == "openai":
            return self._generate_routing_payload_openai(
                query=query,
                question_author=question_author,
                history=history,
                cancel_token=cancel_token,
            )
        if provider == "gemini":
            return self._generate_routing_payload_gemini(
                query=query,
                question_author=question_author,
                history=history,
                cancel_token=cancel_token,
            )
        if provider in {"llama", "llama_cpp"}:
            return self._generate_routing_payload_llama(
                query=query,
                question_author=question_author,
                history=history,
                cancel_token=cancel_token,
            )
        raise ValueError(
            "Unsupported routing provider: "
            f"{self._provider}. Use 'openai', 'gemini', or 'llama_cpp'."
        )

    def _generate_routing_payload_openai(
        self,
        *,
        query: str,
        question_author: str | None,
        history: Sequence[ChatHistoryEntry] | None,
        cancel_token: CancellationToken | None = None,
    ) -> str:
        return generate_openai_response(
            api_key=self._openai_api_key,
            model=self._openai_model,
            system_prompt=self._routing_system_prompt(),
            user_prompt=self._routing_user_prompt(
                query=query,
                question_author=question_author,
                history=history,
            ),
            max_output_tokens=self._max_new_tokens,
            reasoning_effort=self._reasoning_effort,
            json_schema_name="routing",
            json_schema=self._routing_schema(),
            cancel_token=cancel_token,
        )

    def _generate_routing_payload_gemini(
        self,
        *,
        query: str,
        question_author: str | None,
        history: Sequence[ChatHistoryEntry] | None,
        cancel_token: CancellationToken | None = None,
    ) -> str:
        if not self._gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Please set it in .env")
        if not self._gemini_model:
            raise RuntimeError("Gemini model is not set for routing.")
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError("google-genai is required for Gemini access.") from exc

        client = _genai_client(self._gemini_api_key)
        request_config: dict[str, object] = {
            "temperature": float(self._temperature),
            "max_output_tokens": max(1, int(self._max_new_tokens)),
            "response_mime_type": "application/json",
            "response_json_schema": self._routing_schema(),
            "system_instruction": self._routing_system_prompt(),
        }
        limiter_kwargs: dict[str, object] = {
            "max_requests_per_minute": self._gemini_requests_per_minute,
        }
        if cancel_token is not None:
            limiter_kwargs["cancel_token"] = cancel_token
        wait_for_gemini_rate_limit(**limiter_kwargs)
        self._raise_if_cancelled(cancel_token)
        request_kwargs = {
            "model": self._gemini_model,
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": self._routing_user_prompt(
                                query=query,
                                question_author=question_author,
                                history=history,
                            )
                        }
                    ],
                },
            ],
            "config": genai.types.GenerateContentConfig(**request_config),
        }
        if cancel_token is None:
            response = client.models.generate_content(**request_kwargs)
            return (response.text or "").strip()

        chunks = client.models.generate_content_stream(**request_kwargs)
        text_parts: list[str] = []
        try:
            for chunk in chunks:
                cancel_token.raise_if_cancelled()
                text = getattr(chunk, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug(
                        "Failed to close cancelled Gemini routing stream.",
                        exc_info=True,
                    )
        cancel_token.raise_if_cancelled()
        return "".join(text_parts).strip()

    def _generate_routing_payload_llama(
        self,
        *,
        query: str,
        question_author: str | None,
        history: Sequence[ChatHistoryEntry] | None,
        cancel_token: CancellationToken | None = None,
    ) -> str:
        if not self._llama_model_path:
            raise RuntimeError("Routing llama_model_path is not set.")

        llama = _llama_client(
            model_path=self._llama_model_path,
            ctx_size=self._llm_ctx_size,
            threads=self._llm_threads,
            gpu_layers=self._llm_gpu_layers,
        )
        completion_kwargs: dict[str, object] = {
            "messages": [
                {"role": "system", "content": self._routing_system_prompt()},
                {
                    "role": "user",
                    "content": self._routing_user_prompt(
                        query=query,
                        question_author=question_author,
                        history=history,
                    ),
                },
            ],
            "max_tokens": max(1, int(self._max_new_tokens)),
            "temperature": float(self._temperature),
            "grammar": _llama_grammar_from_schema(self._routing_schema()),
        }
        if cancel_token is not None:
            try:
                from llama_cpp import StoppingCriteriaList
            except ImportError:
                stopping_criteria_factory = None
            else:
                stopping_criteria_factory = StoppingCriteriaList
            if stopping_criteria_factory is not None:
                completion_kwargs["stopping_criteria"] = stopping_criteria_factory(
                    [lambda _tokens, _scores: cancel_token.is_cancelled]
                )
        result = llama.create_chat_completion(**completion_kwargs)
        self._raise_if_cancelled(cancel_token)
        return (
            (result.get("choices", [{}])[0].get("message", {}) or {}).get("content")
            or ""
        ).strip()

    @staticmethod
    def _raise_if_cancelled(cancel_token: CancellationToken | None) -> None:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

    def _routing_system_prompt(self) -> str:
        prompt = self._render_routing_template(
            self._load_routing_prompt_template(self._prompt_name)
        )
        state_path = self._routing_prompt_path("discord_state_routing")
        if state_path is not None and state_path.is_file():
            prompt += "\n\n" + state_path.read_text(encoding="utf-8")
        return prompt

    def _render_routing_template(self, template: str) -> str:
        today = reference_now()
        weekday = ["月", "火", "水", "木", "金", "土", "日"][today.weekday()]
        today_label = today.strftime("%Y年%m月%d日") + f"（{weekday}）"
        material_limit = str(max(1, int(self._material_search_max_names)))
        return (template or "").replace("{today_label}", today_label).replace(
            "{material_search_max_names}",
            material_limit,
        )

    def _load_routing_prompt_template(self, prompt_name: str) -> str:
        key = str(prompt_name or "routing").strip() or "routing"
        cached = self._routing_prompt_template_cache.get(key)
        if cached is not None:
            return cached

        value = ""
        path = self._routing_prompt_path(key)
        if path is not None and path.exists():
            try:
                value = path.read_text(encoding="utf-8").strip()
            except OSError:
                logger.exception("Failed to load routing prompt file: %s", path)
        if not value:
            value = _DEFAULT_ROUTING_SYSTEM_PROMPT
        self._routing_prompt_template_cache[key] = value
        return value

    def _routing_prompt_path(self, prompt_name: str) -> Path | None:
        resolved = Path(__file__).resolve()
        if len(resolved.parents) <= 5:
            return None
        prompts_dir = self._prompts_dir or resolved.parents[5] / "assets" / "prompts"
        file_name = str(prompt_name or "routing").strip() or "routing"
        candidate = Path(file_name)
        if candidate.suffix != ".md":
            candidate = candidate.with_suffix(".md")
        if candidate.is_absolute():
            return candidate
        return prompts_dir / candidate

    @staticmethod
    def _format_routing_history(history: Sequence[ChatHistoryEntry] | None) -> str:
        if not history:
            return "（履歴なし）"
        lines: list[str] = []
        for user_text, assistant_text, _ in history:
            user_value = (user_text or "").strip()
            assistant_value = (assistant_text or "").strip()
            if user_value:
                lines.append(f"ユーザー: {user_value}")
            if assistant_value:
                lines.append(f"アシスタント: {assistant_value}")
        return "\n".join(lines) if lines else "（履歴なし）"

    def _routing_user_prompt(
        self,
        *,
        query: str,
        question_author: str | None,
        history: Sequence[ChatHistoryEntry] | None,
    ) -> str:
        history_text = self._format_routing_history(history)
        author_value = " ".join(
            segment.strip()
            for segment in str(question_author or "").splitlines()
            if segment.strip()
        )
        question_block = (query or "").strip()
        if author_value:
            question_block = f"author: {author_value}\n{question_block}"
        return (
            "## それまでのチャット履歴\n"
            f"{history_text}\n\n"
            "## 今回の質問\n"
            f"{question_block}\n\n"
            "## 出力要件\n"
            "- 指定された全フィールドを含むJSON objectを1つだけ返すこと。"
        )

    def _parse_routing_payload(self, text: str) -> RoutingDecision | None:
        payload = self._load_json_payload((text or "").strip())
        if not isinstance(payload, dict):
            return None
        if any(field not in payload for field in _ROUTING_FIELDS):
            return None

        target_model = str(payload.get("target_model") or "").strip().lower()
        if target_model not in _TARGET_MODEL_VALUES:
            return None
        recency_mode = str(payload.get("recency_mode") or "").strip().lower()
        if recency_mode not in _RECENCY_VALUES:
            return None
        for field in _ROUTING_BOOL_FIELDS:
            if not isinstance(payload.get(field), bool):
                return None

        if target_model == "refusal":
            return RoutingDecision(target_model="refusal")

        material_names = self._normalize_material_names(
            payload.get("material_names"),
            max_items=self._material_search_max_names,
        )
        if target_model != "material_search":
            material_names = []

        raw_queries = payload.get("discord_queries", [])
        if not isinstance(raw_queries, list) or len(raw_queries) > 5:
            return None
        try:
            discord_queries = [DiscordStateQuery.from_mapping(row) for row in raw_queries if isinstance(row, dict)]
        except ValueError:
            return None
        if len(discord_queries) != len(raw_queries):
            return None

        return RoutingDecision(
            target_model=target_model,
            recency_mode=recency_mode,
            material_names=material_names,
            use_additional_memory=bool(payload.get("use_additional_memory")),
            standalone_query=(
                payload["standalone_query"].strip()
                if isinstance(payload.get("standalone_query"), str) else ""
            ),
            discord_queries=discord_queries,
        )

    def _routing_schema(self) -> dict[str, object]:
        return {
            "type": "object",
            "properties": {
                "target_model": {
                    "type": "string",
                    "enum": ["rag", "material_search", "refusal"],
                },
                "material_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": max(1, int(self._material_search_max_names)),
                },
                "recency_mode": {
                    "type": "string",
                    "enum": ["off", "soft", "hard"],
                },
                "use_additional_memory": {"type": "boolean"},
                "standalone_query": {"type": "string"},
                "discord_queries": discord_query_schema(),
            },
            "required": [*_ROUTING_FIELDS, "standalone_query", "discord_queries"],
            "additionalProperties": False,
        }

    @staticmethod
    def _load_json_payload(text: str) -> dict[str, object] | None:
        cleaned = QueryRouter._strip_code_fence(text).strip()
        if not cleaned:
            return None
        parsed = QueryRouter._load_json_object(cleaned)
        if parsed is not None:
            return parsed
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        return QueryRouter._load_json_object(cleaned[start : end + 1])

    @staticmethod
    def _load_json_object(text: str) -> dict[str, object] | None:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            return parsed
        return None

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        stripped = text.strip()
        if not stripped.startswith("```"):
            return text
        lines = stripped.splitlines()
        if len(lines) < 2 or not lines[-1].strip().startswith("```"):
            return text
        return "\n".join(lines[1:-1]).strip()

    @staticmethod
    def _normalize_material_names(raw: object, *, max_items: int) -> list[str]:
        values: list[str] = []
        if isinstance(raw, str):
            candidate = raw.strip()
            if candidate:
                values = [candidate]
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    values.append(item.strip())

        deduped: list[str] = []
        seen: set[str] = set()
        for item in values:
            key = item.casefold()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= max(1, int(max_items)):
                break
        return deduped


@lru_cache(maxsize=4)
def _genai_client(api_key: str):
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai is required for Gemini access.") from exc
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=16)
def _llama_client(
    *,
    model_path: str,
    ctx_size: int,
    threads: int,
    gpu_layers: int,
):
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is not installed. Please install it to use llama.cpp."
        ) from exc
    return Llama(
        model_path=model_path,
        n_ctx=max(1, int(ctx_size)),
        n_threads=max(1, int(threads)),
        n_gpu_layers=int(gpu_layers),
    )


def _llama_grammar_from_schema(schema: dict[str, object]):
    try:
        from llama_cpp import LlamaGrammar
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is required for llama.cpp JSON schema grammar."
        ) from exc
    return LlamaGrammar.from_json_schema(
        json.dumps(schema, ensure_ascii=False),
        verbose=False,
    )
