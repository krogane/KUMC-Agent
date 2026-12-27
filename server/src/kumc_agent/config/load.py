from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency in test runtime
    def load_dotenv(*args, **kwargs):  # type: ignore[no-redef]
        return False

from kumc_agent.config.env_map import ENV_BINDINGS
from kumc_agent.config.merge import MergeError, deep_merge
from kumc_agent.config.schema import (
    AppSection,
    EmbeddingSection,
    FeatureSection,
    FunctionCallSection,
    HeavyRagSection,
    HeavySection,
    RagGenerationProfileSection,
    RagGenerationSection,
    IndexingChunkingSection,
    IndexingEmbeddingCacheSection,
    IndexingIncrementalSection,
    IndexingPublishSection,
    IndexingRefreshSection,
    IndexingSection,
    IndexingStagesSection,
    IntegrationCraftersColonySection,
    IntegrationDiscordSection,
    IntegrationDriveSection,
    IntegrationOpenClawSection,
    IntegrationSection,
    LLMSection,
    ModelSection,
    OpsRagasMetricsSection,
    OpsSection,
    ProviderSection,
    RagHistorySection,
    RagPromptTextSection,
    RagRoutingSection,
    RagSection,
    RagEvidenceSection,
    RerankerSection,
    RetrievalSection,
    RuntimeConfig,
    SchedulerSection,
    SecuritySection,
    SourcesSection,
)

OPS_FILES = (
    "app.yaml",
    "providers.yaml",
    "security.yaml",
    "scheduler.yaml",
    "features.yaml",
    "model.yaml",
)

DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_LIGHT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_HEAVY_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_HEAVY_OPENCLAW_MODEL = "openai/gpt-6-luna"


class ConfigLoadError(RuntimeError):
    pass


def _yaml_load(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:
        yaml = None

    if not path.exists():
        raise ConfigLoadError(f"Config file not found: {path}")

    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        payload = yaml.safe_load(text)
    else:
        payload = _fallback_yaml_load(text)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigLoadError(f"Config root must be object: {path}")
    return payload


def _fallback_yaml_load(text: str) -> dict[str, Any]:
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if raw.lstrip().startswith("#"):
            continue
        lines.append(raw.rstrip())
    if not lines:
        return {}
    node, index = _parse_yaml_node(lines, 0, _indent_of(lines[0]))
    if index < len(lines):
        raise ConfigLoadError("Failed to parse YAML payload completely.")
    if not isinstance(node, dict):
        raise ConfigLoadError("Fallback YAML parser expects mapping root.")
    return node


def _parse_yaml_node(
    lines: list[str],
    index: int,
    indent: int,
) -> tuple[object, int]:
    if index >= len(lines):
        return {}, index
    current = lines[index]
    if _indent_of(current) < indent:
        return {}, index
    stripped = current[_indent_of(current) :]
    if stripped.startswith("- "):
        return _parse_yaml_list(lines, index, indent)
    return _parse_yaml_dict(lines, index, indent)


def _parse_yaml_dict(
    lines: list[str],
    index: int,
    indent: int,
) -> tuple[dict[str, object], int]:
    result: dict[str, object] = {}
    i = index
    while i < len(lines):
        line = lines[i]
        current_indent = _indent_of(line)
        if current_indent < indent:
            break
        if current_indent > indent:
            raise ConfigLoadError(f"Invalid YAML indentation near: {line}")
        stripped = line[current_indent:]
        if stripped.startswith("- "):
            break
        if ":" not in stripped:
            raise ConfigLoadError(f"Invalid YAML mapping row: {line}")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ConfigLoadError(f"Invalid YAML key: {line}")
        if value:
            result[key] = _parse_yaml_scalar(value)
            i += 1
            continue

        i += 1
        if i >= len(lines) or _indent_of(lines[i]) <= current_indent:
            result[key] = {}
            continue
        child_indent = _indent_of(lines[i])
        child, i = _parse_yaml_node(lines, i, child_indent)
        result[key] = child
    return result, i


def _parse_yaml_list(
    lines: list[str],
    index: int,
    indent: int,
) -> tuple[list[object], int]:
    result: list[object] = []
    i = index
    while i < len(lines):
        line = lines[i]
        current_indent = _indent_of(line)
        if current_indent < indent:
            break
        if current_indent != indent:
            raise ConfigLoadError(f"Invalid YAML list indentation near: {line}")
        stripped = line[current_indent:]
        if not stripped.startswith("- "):
            break
        value = stripped[2:].strip()
        if value:
            result.append(_parse_yaml_scalar(value))
            i += 1
            continue
        i += 1
        if i >= len(lines) or _indent_of(lines[i]) <= current_indent:
            result.append({})
            continue
        child_indent = _indent_of(lines[i])
        child, i = _parse_yaml_node(lines, i, child_indent)
        result.append(child)
    return result, i


def _parse_yaml_scalar(value: str) -> object:
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none"}:
        return None
    if value.startswith(("'", '"')) and value.endswith(("'", '"')) and len(value) >= 2:
        return value[1:-1]
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    if re.fullmatch(r"[+-]?\d+\.\d+", value):
        return float(value)
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part.strip()) for part in inner.split(",")]
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        if not inner:
            return {}
        payload: dict[str, object] = {}
        for part in inner.split(","):
            token = part.strip()
            if not token:
                continue
            if ":" not in token:
                raise ConfigLoadError(f"Invalid inline mapping token: {token}")
            key, raw = token.split(":", 1)
            payload[key.strip().strip("'\"")] = _parse_yaml_scalar(raw.strip())
        return payload
    return value


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _set_deep(target: dict[str, Any], path: str, value: object) -> None:
    parts = path.split(".")
    current = target
    for part in parts[:-1]:
        if part not in current:
            raise ConfigLoadError(f"Unknown config key from env: {path}")
        next_value = current[part]
        if not isinstance(next_value, dict):
            raise ConfigLoadError(f"Invalid env target path: {path}")
        current = next_value
    leaf = parts[-1]
    if leaf not in current:
        raise ConfigLoadError(f"Unknown config key from env: {path}")
    current[leaf] = value


def _apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    updated = dict(config)
    for binding in ENV_BINDINGS:
        raw = os.getenv(binding.env_name)
        if raw is None or (binding.skip_blank and not raw.strip()):
            continue
        parsed = binding.parser(raw)
        _set_deep(updated, binding.path, parsed)
    return updated


def _resolve_path(base_dir: Path, value: str) -> Path:
    expanded = os.path.expandvars(value)
    path = Path(expanded).expanduser()
    if path.is_absolute():
        return path
    return base_dir / path


def _resolve_optional_path_str(base_dir: Path, value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    return str(_resolve_path(base_dir, raw))


def _backfill_default_config_values(config: dict[str, Any]) -> dict[str, Any]:
    updated = dict(config)
    heavy = updated.get("heavy")
    if "heavy" not in updated:
        heavy = {}
        updated["heavy"] = heavy
    if isinstance(heavy, dict):
        heavy.setdefault("command_prefix", "/heavy")
        heavy.setdefault("daily_limit", 20)
        heavy.setdefault("openclaw_model", DEFAULT_HEAVY_OPENCLAW_MODEL)
        heavy.setdefault("openclaw_reasoning_effort", "high")
        heavy_rag = heavy.get("rag")
        if "rag" not in heavy:
            heavy_rag = {}
            heavy["rag"] = heavy_rag
        if isinstance(heavy_rag, dict):
            heavy_rag.setdefault("openai_model", DEFAULT_HEAVY_OPENAI_MODEL)
            heavy_rag.setdefault("reasoning_effort", "high")

    integrations = updated.get("integrations")
    if not isinstance(integrations, dict):
        integrations = {}
        updated["integrations"] = integrations
    integrations.setdefault("openai_api_key", "")
    discord = integrations.get("discord")
    if not isinstance(discord, dict):
        discord = {}
        integrations["discord"] = discord
    discord.setdefault("source_guild_allow_list", [])
    discord.setdefault("tombstone_retention_days", 90)
    openclaw = integrations.get("openclaw")
    if not isinstance(openclaw, dict):
        openclaw = {}
        integrations["openclaw"] = openclaw
    openclaw.setdefault("enabled", True)
    openclaw.setdefault("agent", "main")
    openclaw.setdefault("model", "")
    openclaw.setdefault("reasoning_effort", "low")
    openclaw.setdefault("config_dir", "configs/openclaw")
    openclaw.setdefault("timeout_seconds", 120.0)
    openclaw.setdefault("rag_worker_enabled", True)
    openclaw.setdefault("rag_direct_answer_enabled", False)
    openclaw.setdefault("rag_worker_capability_ttl_seconds", 150.0)
    openclaw.setdefault("rag_worker_request_timeout_seconds", 120.0)
    openclaw.setdefault("rag_worker_max_concurrent_executions", 1)
    openclaw.setdefault("rag_worker_max_pending_executions", 4)
    openclaw.setdefault("rag_worker_queue_timeout_seconds", 0.25)
    openclaw.setdefault("rag_worker_max_connection_handlers", 8)
    openclaw.setdefault("rag_worker_shutdown_timeout_seconds", 10.0)
    openclaw.setdefault("history_max_turns", 6)
    openclaw.setdefault("history_max_characters", 12000)
    openclaw.setdefault("history_user_max_characters", 2000)
    openclaw.setdefault("history_assistant_max_characters", 4000)
    openclaw.setdefault("history_source_max_count", 5)
    openclaw.setdefault("history_source_max_characters", 300)

    scheduler = updated.get("scheduler")
    if not isinstance(scheduler, dict):
        scheduler = {}
        updated["scheduler"] = scheduler
    scheduler.setdefault("auto_index_catch_up_window_minutes", 360)
    scheduler.setdefault("auto_index_retry_initial_delay_seconds", 60.0)
    scheduler.setdefault("auto_index_retry_max_delay_seconds", 900.0)
    scheduler.setdefault("auto_index_retry_backoff_multiplier", 2.0)

    security = updated.get("security")
    if not isinstance(security, dict):
        security = {}
        updated["security"] = security
    security.setdefault("discord_question_guild_allow_list", [])

    rag = updated.get("rag")
    if not isinstance(rag, dict):
        rag = {}
        updated["rag"] = rag
    routing = rag.get("routing")
    if not isinstance(routing, dict):
        routing = {}
        rag["routing"] = routing
    provider_config = updated.get("providers", {})
    if not isinstance(provider_config, dict):
        provider_config = {}
    function_call = provider_config.get("function_call", {})
    if not isinstance(function_call, dict):
        function_call = {}
    routing.setdefault("enabled", function_call.get("enabled", True))
    routing.setdefault("provider", function_call.get("provider", "gemini"))
    routing.setdefault("openai_model", DEFAULT_LIGHT_OPENAI_MODEL)
    routing.setdefault("gemini_model", function_call.get("gemini_model", ""))
    routing.setdefault(
        "llama_model_path",
        function_call.get("llama_model_path", ""),
    )
    routing.setdefault("prompt_name", "routing")
    routing.setdefault("reasoning_effort", "none")
    routing.setdefault("temperature", 0.0)
    routing.setdefault("max_new_tokens", 2048)
    routing.setdefault("log_enabled", False)
    routing.setdefault("material_search_max_names", 3)

    generation = rag.get("generation")
    if not isinstance(generation, dict):
        generation = {}
        rag["generation"] = generation
    for profile_name in ("rag", "no_rag", "refusal"):
        profile = generation.get(profile_name)
        if not isinstance(profile, dict):
            profile = {}
            generation[profile_name] = profile
        profile.setdefault(
            "openai_model",
            DEFAULT_OPENAI_MODEL if profile_name == "rag" else DEFAULT_LIGHT_OPENAI_MODEL,
        )
    return updated


def load_runtime_config(*, base_dir: Path | None = None) -> RuntimeConfig:
    resolved_base_dir = base_dir or Path(__file__).resolve().parents[3]
    load_dotenv(resolved_base_dir / ".env", override=False)

    merged: dict[str, Any] = {}
    for file_name in OPS_FILES:
        payload = _yaml_load(resolved_base_dir / "configs" / "ops" / file_name)
        try:
            merged = deep_merge(merged, payload, allow_new_keys=True)
        except MergeError as exc:
            raise ConfigLoadError(str(exc)) from exc
    merged = _backfill_default_config_values(merged)

    try:
        merged = _apply_env_overrides(merged)
    except (ValueError, ConfigLoadError) as exc:
        raise ConfigLoadError(str(exc)) from exc

    return _to_runtime_config(
        merged=merged,
        base_dir=resolved_base_dir,
    )


def _to_runtime_config(
    *,
    merged: dict[str, Any],
    base_dir: Path,
) -> RuntimeConfig:
    app = merged["app"]
    providers = merged["providers"]
    security = merged["security"]
    scheduler = merged["scheduler"]
    features = merged["features"]
    rag = merged.get("rag", {})
    heavy = merged.get("heavy", {})
    indexing = merged.get("indexing", {})
    ops = merged.get("ops", {})
    integrations = merged.get("integrations", {})
    model = merged.get("model", {})

    rag_routing = rag.get("routing", {})
    rag_evidence = rag.get("evidence", {})
    rag_history = rag.get("history", {})
    rag_generation = rag.get("generation", {})
    rag_prompt_texts = rag.get("prompt_texts", {})
    rag_generation_rag = rag_generation.get("rag", {})
    rag_generation_no_rag = rag_generation.get("no_rag", {})
    rag_generation_refusal = rag_generation.get("refusal", {})
    indexing_chunking = indexing.get("chunking", {})
    indexing_stages = indexing.get("stages", {})
    indexing_refresh = indexing.get("refresh", {})
    indexing_publish = indexing.get("publish", {})
    indexing_embedding_cache = indexing.get("embedding_cache", {})
    indexing_incremental = indexing.get("incremental", {})
    ops_ragas_metrics = ops.get("ragas_metrics", {})

    if not isinstance(heavy, dict):
        raise ConfigLoadError("heavy must be an object")
    heavy_command_prefix = str(
        heavy.get("command_prefix", "/heavy") or ""
    ).strip()
    if (
        not heavy_command_prefix.startswith("/")
        or len(heavy_command_prefix) <= 1
        or any(character.isspace() for character in heavy_command_prefix)
    ):
        raise ConfigLoadError(
            "heavy.command_prefix must be a non-empty '/'-prefixed token"
        )
    heavy_mode_token = heavy_command_prefix[1:].casefold()
    if heavy_mode_token in {"fast", "build-index", "eval", "stop"}:
        raise ConfigLoadError("heavy.command_prefix conflicts with a reserved command")
    raw_heavy_daily_limit = heavy.get("daily_limit", 20)
    if isinstance(raw_heavy_daily_limit, bool) or (
        isinstance(raw_heavy_daily_limit, float)
        and not raw_heavy_daily_limit.is_integer()
    ):
        raise ConfigLoadError("heavy.daily_limit must be an integer")
    try:
        heavy_daily_limit = int(raw_heavy_daily_limit)
    except (TypeError, ValueError) as exc:
        raise ConfigLoadError("heavy.daily_limit must be an integer") from exc
    if heavy_daily_limit <= 0:
        raise ConfigLoadError("heavy.daily_limit must be greater than zero")
    heavy_openclaw_model = str(
        heavy.get("openclaw_model", DEFAULT_HEAVY_OPENCLAW_MODEL) or ""
    ).strip()
    if not heavy_openclaw_model:
        raise ConfigLoadError("heavy.openclaw_model must not be empty")
    heavy_rag = heavy.get("rag", {})
    if not isinstance(heavy_rag, dict):
        raise ConfigLoadError("heavy.rag must be an object")
    heavy_rag_openai_model = str(
        heavy_rag.get("openai_model", DEFAULT_HEAVY_OPENAI_MODEL) or ""
    ).strip()
    if not heavy_rag_openai_model:
        raise ConfigLoadError("heavy.rag.openai_model must not be empty")
    heavy_rag_reasoning_effort = str(
        heavy_rag.get("reasoning_effort", "high") or ""
    ).strip()
    if not heavy_rag_reasoning_effort:
        raise ConfigLoadError("heavy.rag.reasoning_effort must not be empty")

    embedding_dimensions = int(providers["embeddings"]["dimensions"])
    if embedding_dimensions <= 0:
        raise ConfigLoadError("providers.embeddings.dimensions must be greater than zero")

    special_channel_names_raw = rag_history.get("special_channel_names", ["kumc-agent"])
    if isinstance(special_channel_names_raw, str):
        special_channel_names = [
            part.strip()
            for part in special_channel_names_raw.split(",")
            if part.strip()
        ]
    elif isinstance(special_channel_names_raw, list):
        special_channel_names = [str(part).strip() for part in special_channel_names_raw if str(part).strip()]
    else:
        special_channel_names = ["kumc-agent"]
    if not special_channel_names:
        special_channel_names = ["kumc-agent"]

    def _build_generation_profile(
        section: dict[str, Any],
        *,
        default_prompt_name: str,
        fallback: RagGenerationProfileSection | None = None,
    ) -> RagGenerationProfileSection:
        provider_default = (
            fallback.provider
            if fallback is not None
            else str(providers["llm"]["provider"])
        )
        openai_model_default = (
            fallback.openai_model
            if fallback is not None
            else DEFAULT_OPENAI_MODEL
        )
        gemini_model_default = (
            fallback.gemini_model
            if fallback is not None
            else str(providers["llm"]["gemini_model"])
        )
        llama_model_path_default = (
            fallback.llama_model_path
            if fallback is not None
            else str(providers["llm"]["llama_model_path"])
        )
        temperature_default = (
            fallback.temperature
            if fallback is not None
            else float(providers["llm"]["temperature"])
        )
        max_output_tokens_default = (
            fallback.max_output_tokens
            if fallback is not None
            else int(providers["llm"]["max_output_tokens"])
        )
        thinking_level_default = (
            fallback.thinking_level
            if fallback is not None
            else str(providers["llm"]["thinking_level"])
        )
        prompt_name_default = (
            fallback.prompt_name if fallback is not None else default_prompt_name
        )
        return RagGenerationProfileSection(
            provider=str(section.get("provider", provider_default)),
            openai_model=str(
                section.get("openai_model", openai_model_default)
            ).strip()
            or openai_model_default,
            gemini_model=str(section.get("gemini_model", gemini_model_default)),
            llama_model_path=str(
                section.get("llama_model_path", llama_model_path_default)
            ),
            temperature=float(section.get("temperature", temperature_default)),
            max_output_tokens=int(
                section.get("max_output_tokens", max_output_tokens_default)
            ),
            thinking_level=str(section.get("thinking_level", thinking_level_default)),
            prompt_name=str(section.get("prompt_name", prompt_name_default)),
        )

    rag_generation_profile = _build_generation_profile(
        rag_generation_rag,
        default_prompt_name="answer_rag",
    )
    no_rag_generation_profile = _build_generation_profile(
        rag_generation_no_rag,
        default_prompt_name="answer_no_rag",
        fallback=rag_generation_profile,
    )
    refusal_generation_profile = _build_generation_profile(
        rag_generation_refusal,
        default_prompt_name="answer_refusal",
        fallback=no_rag_generation_profile,
    )
    routing_provider = str(
        rag_routing.get(
            "provider",
            providers["function_call"].get("provider", "gemini"),
        )
    )
    routing_openai_model = str(
        rag_routing.get("openai_model", DEFAULT_LIGHT_OPENAI_MODEL)
    ).strip() or DEFAULT_LIGHT_OPENAI_MODEL
    routing_gemini_model = str(
        rag_routing.get(
            "gemini_model",
            providers["function_call"].get("gemini_model", ""),
        )
    )
    routing_llama_model_path = str(
        rag_routing.get(
            "llama_model_path",
            providers["function_call"].get("llama_model_path", ""),
        )
    )
    routing_prompt_name = str(rag_routing.get("prompt_name", "routing")).strip() or "routing"
    runtime = RuntimeConfig(
        base_dir=base_dir,
        app=AppSection(
            command_prefix=str(app["command_prefix"]),
            index_command_prefix=str(app["index_command_prefix"]),
            max_input_characters=int(app["max_input_characters"]),
            log_level=str(app["log_level"]),
            data_dir=_resolve_path(base_dir, str(app["data_dir"])),
            raw_dir=_resolve_path(base_dir, str(app["raw_dir"])),
            chunks_path=_resolve_path(base_dir, str(app["chunks_path"])),
            index_dir=_resolve_path(base_dir, str(app["index_dir"])),
            eval_dir=_resolve_path(base_dir, str(app["eval_dir"])),
            cache_dir=_resolve_path(base_dir, str(app["cache_dir"])),
            answer_record_log_path=_resolve_path(
                base_dir,
                str(app["answer_record_log_path"]),
            ),
            source_max_count=int(app["source_max_count"]),
        ),
        providers=ProviderSection(
            llm=LLMSection(
                provider=str(providers["llm"]["provider"]),
                gemini_model=str(providers["llm"]["gemini_model"]),
                llama_model_path=str(providers["llm"]["llama_model_path"]),
                temperature=float(providers["llm"]["temperature"]),
                max_output_tokens=int(providers["llm"]["max_output_tokens"]),
                thinking_level=str(providers["llm"]["thinking_level"]),
                threads=int(providers["llm"].get("threads", 4)),
                gpu_layers=int(providers["llm"].get("gpu_layers", 0)),
            ),
            embeddings=EmbeddingSection(
                provider=str(providers["embeddings"]["provider"]),
                model=str(providers["embeddings"]["model"]),
                dimensions=embedding_dimensions,
                document_cache_max_entries=max(0, int(providers["embeddings"].get("document_cache_max_entries", 0))),
            ),
            reranker=RerankerSection(
                model=str(providers["reranker"]["model"]),
                enabled=bool(providers["reranker"]["enabled"]),
            ),
            function_call=FunctionCallSection(
                enabled=bool(providers["function_call"]["enabled"]),
                provider=str(providers["function_call"]["provider"]),
                gemini_model=str(providers["function_call"]["gemini_model"]),
                llama_model_path=str(providers["function_call"]["llama_model_path"]),
            ),
        ),
        security=SecuritySection(
            maintenance_command_author_ids=[
                int(v) for v in security["maintenance_command_author_ids"]
            ],
            discord_question_guild_allow_list=[
                int(v) for v in security["discord_question_guild_allow_list"]
            ],
        ),
        scheduler=SchedulerSection(
            auto_index_enabled=bool(scheduler["auto_index_enabled"]),
            auto_index_time=str(scheduler["auto_index_time"]),
            auto_index_weekdays=[int(v) for v in scheduler["auto_index_weekdays"]],
            auto_index_catch_up_window_minutes=max(
                1,
                int(scheduler.get("auto_index_catch_up_window_minutes", 360)),
            ),
            auto_index_retry_initial_delay_seconds=max(
                1.0,
                float(
                    scheduler.get("auto_index_retry_initial_delay_seconds", 60.0)
                ),
            ),
            auto_index_retry_max_delay_seconds=max(
                max(
                    1.0,
                    float(
                        scheduler.get(
                            "auto_index_retry_initial_delay_seconds",
                            60.0,
                        )
                    ),
                ),
                float(scheduler.get("auto_index_retry_max_delay_seconds", 900.0)),
            ),
            auto_index_retry_backoff_multiplier=max(
                1.0,
                float(scheduler.get("auto_index_retry_backoff_multiplier", 2.0)),
            ),
        ),
        features=FeatureSection(
            rag=bool(features["rag"]),
            indexing=bool(features["indexing"]),
            eval=bool(features["eval"]),
            http=bool(features["http"]),
            recency_mode=str(features.get("recency_mode", "off")),
            sources=SourcesSection(
                drive=bool(features["sources"]["drive"]),
                discord=bool(features["sources"]["discord"]),
                hatenablog=bool(features["sources"]["hatenablog"]),
                crafters_colony=bool(features["sources"]["crafters_colony"]),
                x=bool(features["sources"].get("x", True)),
            ),
            retrieval=RetrievalSection(
                top_k=int(features["retrieval"]["top_k"]),
                dense_top_k=int(features["retrieval"]["dense_top_k"]),
                sparse_top_k=int(features["retrieval"]["sparse_top_k"]),
                sparse_initial_sparse_top_k=int(
                    features["retrieval"].get(
                        "sparse_initial_sparse_top_k",
                        features["retrieval"]["sparse_top_k"],
                    )
                ),
                rerank_pool_size=int(features["retrieval"]["rerank_pool_size"]),
                rrf_k=int(features["retrieval"].get("rrf_k", 60)),
                dense_rrf_weight=float(
                    features["retrieval"].get("dense_rrf_weight", 1.0)
                ),
                sparse_rrf_weight=float(
                    features["retrieval"].get("sparse_rrf_weight", 1.0)
                ),
                mmr_lambda=float(features["retrieval"]["mmr_lambda"]),
                recency_weight_soft=float(
                    features["retrieval"].get(
                        "recency_weight_soft",
                        features["retrieval"].get("recency_weight", 0.20),
                    )
                ),
                recency_weight_hard=float(
                    features["retrieval"].get("recency_weight_hard", 0.45)
                ),
                recency_half_life_days=float(
                    features["retrieval"].get("recency_half_life_days", 45.0)
                ),
                parent_doc_enabled=bool(
                    features["retrieval"].get("parent_doc_enabled", True)
                ),
                parent_chunk_cap=int(
                    features["retrieval"].get("parent_chunk_cap", 2)
                ),
                material_full_text_char_limit=int(
                    features["retrieval"].get("material_full_text_char_limit", 3000)
                ),
                material_name_candidates_enabled=bool(features["retrieval"].get("material_name_candidates_enabled", False)),
                temporal_ranking_enabled=bool(features["retrieval"].get("temporal_ranking_enabled", False)),
                reference_candidates_enabled=bool(features["retrieval"].get("reference_candidates_enabled", False)),
                recent_message_candidates_enabled=bool(features["retrieval"].get("recent_message_candidates_enabled", False)),
                recent_message_lookback_days=int(features["retrieval"].get("recent_message_lookback_days", 14)),
                recent_message_max_candidates=int(features["retrieval"].get("recent_message_max_candidates", 8)),
                fiscal_year_start_month=int(features["retrieval"].get("fiscal_year_start_month", 4)),
                encyclopedia_publication_year_offset=int(features["retrieval"].get("encyclopedia_publication_year_offset", 1)),
                mmr_enabled=bool(features["retrieval"].get("mmr_enabled", True)),
                parent_context_mode=str(features["retrieval"].get("parent_context_mode", "summary_preferred")),
                context_max_characters=int(features["retrieval"].get("context_max_characters", 0)),
                sudachi_mode=str(features["retrieval"].get("sudachi_mode", "B")),
                sparse_bm25_k1=float(features["retrieval"].get("sparse_bm25_k1", 1.5)),
                sparse_bm25_b=float(features["retrieval"].get("sparse_bm25_b", 0.75)),
                sparse_use_normalized_form=bool(
                    features["retrieval"].get("sparse_use_normalized_form", True)
                ),
                sparse_remove_symbols=bool(
                    features["retrieval"].get("sparse_remove_symbols", True)
                ),
            ),
        ),
        rag=RagSection(
            evidence=RagEvidenceSection(
                enabled=bool(rag_evidence.get("enabled", False)),
                openai_model=str(rag_evidence.get("openai_model", DEFAULT_LIGHT_OPENAI_MODEL)),
                reasoning_effort=str(rag_evidence.get("reasoning_effort", "none")),
                prompt_name=str(rag_evidence.get("prompt_name", "evidence_review")),
                max_output_tokens=int(rag_evidence.get("max_output_tokens", 2048)),
                max_additional_searches=int(rag_evidence.get("max_additional_searches", 2)),
                budget_seconds=float(rag_evidence.get("budget_seconds", 40.0)),
                review_max_characters=int(rag_evidence.get("review_max_characters", 20000)),
                final_max_contexts=int(rag_evidence.get("final_max_contexts", 12)),
            ),
            routing=RagRoutingSection(
                enabled=bool(
                    rag_routing.get(
                        "enabled",
                        providers["function_call"].get("enabled", True),
                    )
                ),
                provider=routing_provider,
                openai_model=routing_openai_model,
                gemini_model=routing_gemini_model,
                llama_model_path=routing_llama_model_path,
                prompt_name=routing_prompt_name,
                reasoning_effort=str(
                    rag_routing.get("reasoning_effort", "none")
                ).strip()
                or "none",
                temperature=float(rag_routing.get("temperature", 0.0)),
                max_new_tokens=int(rag_routing.get("max_new_tokens", 2048)),
                log_enabled=bool(rag_routing.get("log_enabled", False)),
                material_search_max_names=int(
                    rag_routing.get("material_search_max_names", 3)
                ),
            ),
            history=RagHistorySection(
                resolve_followups=bool(rag_history.get("resolve_followups", True)),
                enabled=bool(rag_history.get("enabled", False)),
                max_turns=int(rag_history.get("max_turns", 5)),
                prompt_default_turns=int(rag_history.get("prompt_default_turns", 3)),
                prompt_additional_turns=int(
                    rag_history.get("prompt_additional_turns", 10)
                ),
                special_channel_history_limit=int(
                    rag_history.get("special_channel_history_limit", 30)
                ),
                special_channel_names=special_channel_names,
                special_channel_custom_instruction=str(
                    rag_history.get("special_channel_custom_instruction", "")
                ),
            ),
            generation=RagGenerationSection(
                rag=rag_generation_profile,
                no_rag=no_rag_generation_profile,
                refusal=refusal_generation_profile,
            ),
            prompt_texts=RagPromptTextSection(
                empty_context=str(
                    rag_prompt_texts.get("empty_context", "(コンテキストなし)")
                ),
                empty_history=str(
                    rag_prompt_texts.get("empty_history", "(履歴なし)")
                ),
                history_user_prefix=str(
                    rag_prompt_texts.get("history_user_prefix", "ユーザー: ")
                ),
                history_assistant_prefix=str(
                    rag_prompt_texts.get(
                        "history_assistant_prefix",
                        "アシスタント: ",
                    )
                ),
                history_sources_label=str(
                    rag_prompt_texts.get("history_sources_label", "参照ソース:")
                ),
                gemini_header_chat_history=str(
                    rag_prompt_texts.get(
                        "gemini_header_chat_history",
                        "# チャット履歴",
                    )
                ),
                gemini_header_retry_history=str(
                    rag_prompt_texts.get(
                        "gemini_header_retry_history",
                        "# 再検索前の質問と回答",
                    )
                ),
                gemini_header_circle_info=str(
                    rag_prompt_texts.get(
                        "gemini_header_circle_info",
                        "# サークルの基本情報",
                    )
                ),
                gemini_header_context=str(
                    rag_prompt_texts.get("gemini_header_context", "# コンテキスト")
                ),
                gemini_header_output_format=str(
                    rag_prompt_texts.get(
                        "gemini_header_output_format",
                        "# 出力形式",
                    )
                ),
                gemini_header_instructions=str(
                    rag_prompt_texts.get(
                        "gemini_header_instructions",
                        "## 指示",
                    )
                ),
                gemini_header_question=str(
                    rag_prompt_texts.get(
                        "gemini_header_question",
                        "# ユーザーの質問",
                    )
                ),
                llama_header_question=str(
                    rag_prompt_texts.get("llama_header_question", "### Question")
                ),
                llama_header_previous_attempt=str(
                    rag_prompt_texts.get(
                        "llama_header_previous_attempt",
                        "### Previous attempt (Question/Answer)",
                    )
                ),
                llama_header_circle_info=str(
                    rag_prompt_texts.get(
                        "llama_header_circle_info",
                        "### サークルの基本情報",
                    )
                ),
                llama_header_context=str(
                    rag_prompt_texts.get("llama_header_context", "### Context")
                ),
                llama_header_output_format=str(
                    rag_prompt_texts.get(
                        "llama_header_output_format",
                        "### Output format",
                    )
                ),
                llama_header_instructions=str(
                    rag_prompt_texts.get(
                        "llama_header_instructions",
                        "## 指示",
                    )
                ),
            ),
            fast_model_notice=str(
                rag.get(
                    "fast_model_notice",
                    "※負荷軽減のために軽量モードを使用しました。",
                )
            ),
            answer_json_max_retries=max(
                0,
                int(rag.get("answer_json_max_retries", 2)),
            ),
        ),
        heavy=HeavySection(
            command_prefix=heavy_command_prefix,
            daily_limit=heavy_daily_limit,
            openclaw_model=heavy_openclaw_model,
            openclaw_reasoning_effort=str(heavy.get("openclaw_reasoning_effort", "high")),
            rag=HeavyRagSection(
                openai_model=heavy_rag_openai_model,
                reasoning_effort=heavy_rag_reasoning_effort,
            ),
        ),
        indexing=IndexingSection(
            chunking=IndexingChunkingSection(
                first_recursive_chunk_size=int(
                    indexing_chunking.get("first_recursive_chunk_size", 1024)
                ),
                first_recursive_chunk_overlap=int(
                    indexing_chunking.get("first_recursive_chunk_overlap", 128)
                ),
                second_recursive_chunk_size=int(
                    indexing_chunking.get("second_recursive_chunk_size", 128)
                ),
                second_recursive_chunk_overlap=int(
                    indexing_chunking.get("second_recursive_chunk_overlap", 32)
                ),
                summary_characters=int(indexing_chunking.get("summary_characters", 200)),
                summary_batch_size=max(
                    1,
                    int(indexing_chunking.get("summary_batch_size", 1)),
                ),
                summary_llm_provider=str(
                    indexing_chunking.get("summary_llm_provider", "none")
                ),
                summary_gemini_model=str(
                    indexing_chunking.get(
                        "summary_gemini_model",
                        providers["llm"]["gemini_model"],
                    )
                ),
                summary_llama_model_path=str(
                    indexing_chunking.get(
                        "summary_llama_model_path",
                        providers["llm"]["llama_model_path"],
                    )
                ),
                summary_temperature=float(
                    indexing_chunking.get(
                        "summary_temperature",
                        providers["llm"]["temperature"],
                    )
                ),
                summary_max_output_tokens=int(
                    indexing_chunking.get(
                        "summary_max_output_tokens",
                        providers["llm"]["max_output_tokens"],
                    )
                ),
                summary_thinking_level=str(
                    indexing_chunking.get(
                        "summary_thinking_level",
                        providers["llm"]["thinking_level"],
                    )
                ),
            ),
            stages=IndexingStagesSection(
                second_recursive_enabled=bool(
                    indexing_stages.get("second_recursive_enabled", True)
                ),
                sparse_second_recursive_enabled=bool(
                    indexing_stages.get("sparse_second_recursive_enabled", True)
                ),
                summary_enabled=bool(indexing_stages.get("summary_enabled", True)),
            ),
            refresh=IndexingRefreshSection(
                clear_raw_data=bool(indexing_refresh.get("clear_raw_data", False)),
                clear_first_recursive_chunk_data=bool(
                    indexing_refresh.get("clear_first_recursive_chunk_data", False)
                ),
                clear_second_recursive_chunk_data=bool(
                    indexing_refresh.get("clear_second_recursive_chunk_data", False)
                ),
                clear_summary_chunk_data=bool(
                    indexing_refresh.get("clear_summary_chunk_data", False)
                ),
                update_raw_data=bool(indexing_refresh.get("update_raw_data", True)),
                update_first_recursive_chunk_data=bool(
                    indexing_refresh.get("update_first_recursive_chunk_data", True)
                ),
                update_second_recursive_chunk_data=bool(
                    indexing_refresh.get("update_second_recursive_chunk_data", True)
                ),
                update_sparse_second_recursive_chunk_data=bool(
                    indexing_refresh.get(
                        "update_sparse_second_recursive_chunk_data",
                        True,
                    )
                ),
                update_summary_chunk_data=bool(
                    indexing_refresh.get("update_summary_chunk_data", True)
                ),
            ),
            publish=IndexingPublishSection(
                lock_ttl_seconds=max(
                    30,
                    int(indexing_publish.get("lock_ttl_seconds", 600)),
                ),
                lock_heartbeat_seconds=max(
                    1,
                    int(indexing_publish.get("lock_heartbeat_seconds", 30)),
                ),
                keep_releases=max(
                    2,
                    int(indexing_publish.get("keep_releases", 3)),
                ),
            ),
            embedding_cache=IndexingEmbeddingCacheSection(
                enabled=bool(indexing_embedding_cache.get("enabled", True)),
                compact_after_publish=bool(
                    indexing_embedding_cache.get("compact_after_publish", True)
                ),
            ),
            incremental=IndexingIncrementalSection(
                tombstone_retention_days=max(
                    0,
                    int(
                        indexing_incremental.get(
                            "tombstone_retention_days",
                            90,
                        )
                    ),
                ),
            ),
        ),
        ops=OpsSection(
            warmup_interval_minutes=int(ops.get("warmup_interval_minutes", 60)),
            index_update_estimate_min_minutes=int(
                ops.get("index_update_estimate_min_minutes", 30)
            ),
            index_update_estimate_max_minutes=int(
                ops.get("index_update_estimate_max_minutes", 60)
            ),
            ragas_answer_generation_batch_size=max(
                0,
                int(
                    ops.get(
                        "ragas_answer_generation_batch_size",
                        ops.get("ragas_batch_size", 10),
                    )
                ),
            ),
            ragas_batch_size=max(
                0,
                int(ops.get("ragas_batch_size", 10)),
            ),
            ragas_max_workers=max(
                0,
                int(ops.get("ragas_max_workers", 16)),
            ),
            ragas_timeout_seconds=max(
                0.0,
                float(ops.get("ragas_timeout_seconds", 180.0)),
            ),
            ragas_max_retries=max(
                0,
                int(ops.get("ragas_max_retries", 2)),
            ),
            ragas_answer_cache_enabled=bool(
                ops.get("ragas_answer_cache_enabled", True)
            ),
            ragas_answer_cache_path=_resolve_path(
                base_dir,
                str(
                    ops.get(
                        "ragas_answer_cache_path",
                        "data/eval/cache/ragas_answers.jsonl",
                    )
                ),
            ),
            ragas_disable_history_for_eval=bool(
                ops.get("ragas_disable_history_for_eval", True)
            ),
            ragas_metrics=OpsRagasMetricsSection(
                answer_relevancy_enabled=bool(
                    ops_ragas_metrics.get("answer_relevancy_enabled", True)
                ),
                faithfulness_enabled=bool(
                    ops_ragas_metrics.get("faithfulness_enabled", True)
                ),
                context_precision_enabled=bool(
                    ops_ragas_metrics.get("context_precision_enabled", True)
                ),
                context_recall_enabled=bool(
                    ops_ragas_metrics.get("context_recall_enabled", True)
                ),
            ),
            answer_record_log_enabled=bool(
                ops.get("answer_record_log_enabled", True)
            ),
            search_trace_enabled=bool(ops.get("search_trace_enabled", False)),
            search_trace_path=_resolve_path(
                base_dir, str(ops.get("search_trace_path", "logs/search_trace.jsonl")),
            ),
            search_trace_max_bytes=max(1, int(ops.get("search_trace_max_bytes", 20_000_000))),
            search_trace_backup_count=max(1, int(ops.get("search_trace_backup_count", 3))),
            answer_record_log_path=_resolve_path(
                base_dir,
                str(
                    ops.get(
                        "answer_record_log_path",
                        app.get("answer_record_log_path", "logs/answer_records.jsonl"),
                    )
                ),
            ),
        ),
        integrations=IntegrationSection(
            discord=IntegrationDiscordSection(
                server_state_enabled=bool(integrations.get("discord", {}).get("server_state_enabled", False)),
                state_page_size=max(1, min(100, int(integrations.get("discord", {}).get("state_page_size", 50)))),
                reference_metadata_enabled=bool(integrations.get("discord", {}).get("reference_metadata_enabled", False)),
                bot_token=str(integrations.get("discord", {}).get("bot_token", "")),
                source_guild_allow_list=[
                    int(v)
                    for v in integrations.get("discord", {}).get(
                        "source_guild_allow_list",
                        [],
                    )
                ],
                tombstone_retention_days=max(
                    0,
                    int(
                        integrations.get("discord", {}).get(
                            "tombstone_retention_days",
                            90,
                        )
                    ),
                ),
                stream_edit_interval_seconds=max(
                    0.0,
                    float(
                        integrations.get("discord", {}).get(
                            "stream_edit_interval_seconds",
                            0.75,
                        )
                    ),
                ),
            ),
            openclaw=IntegrationOpenClawSection(
                enabled=bool(integrations.get("openclaw", {}).get("enabled", True)),
                agent=str(integrations.get("openclaw", {}).get("agent", "main")),
                model=str(integrations.get("openclaw", {}).get("model", "")),
                reasoning_effort=str(
                    integrations.get("openclaw", {}).get("reasoning_effort", "low")
                ),
                config_dir=_resolve_path(
                    base_dir,
                    str(
                        integrations.get("openclaw", {}).get(
                            "config_dir",
                            "configs/openclaw",
                        )
                    ),
                ),
                timeout_seconds=max(
                    1.0,
                    float(
                        integrations.get("openclaw", {}).get(
                            "timeout_seconds",
                            120.0,
                        )
                    ),
                ),
                rag_worker_enabled=bool(
                    integrations.get("openclaw", {}).get(
                        "rag_worker_enabled",
                        True,
                    )
                ),
                rag_direct_answer_enabled=bool(
                    integrations.get("openclaw", {}).get(
                        "rag_direct_answer_enabled",
                        False,
                    )
                ),
                rag_worker_capability_ttl_seconds=max(
                    1.0,
                    float(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_capability_ttl_seconds",
                            150.0,
                        )
                    ),
                ),
                rag_worker_request_timeout_seconds=max(
                    1.0,
                    float(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_request_timeout_seconds",
                            120.0,
                        )
                    ),
                ),
                rag_worker_max_concurrent_executions=max(
                    1,
                    int(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_max_concurrent_executions",
                            1,
                        )
                    ),
                ),
                rag_worker_max_pending_executions=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_max_pending_executions",
                            4,
                        )
                    ),
                ),
                rag_worker_queue_timeout_seconds=max(
                    0.0,
                    float(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_queue_timeout_seconds",
                            0.25,
                        )
                    ),
                ),
                rag_worker_max_connection_handlers=max(
                    1,
                    int(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_max_connection_handlers",
                            8,
                        )
                    ),
                ),
                rag_worker_shutdown_timeout_seconds=max(
                    0.1,
                    float(
                        integrations.get("openclaw", {}).get(
                            "rag_worker_shutdown_timeout_seconds",
                            10.0,
                        )
                    ),
                ),
                history_max_turns=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "history_max_turns",
                            6,
                        )
                    ),
                ),
                history_max_characters=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "history_max_characters",
                            12000,
                        )
                    ),
                ),
                history_user_max_characters=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "history_user_max_characters",
                            2000,
                        )
                    ),
                ),
                history_assistant_max_characters=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "history_assistant_max_characters",
                            4000,
                        )
                    ),
                ),
                history_source_max_count=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "history_source_max_count",
                            5,
                        )
                    ),
                ),
                history_source_max_characters=max(
                    0,
                    int(
                        integrations.get("openclaw", {}).get(
                            "history_source_max_characters",
                            300,
                        )
                    ),
                ),
            ),
            drive=IntegrationDriveSection(
                metadata_cards_enabled=bool(integrations.get("drive", {}).get("metadata_cards_enabled", False)),
                folder_id=str(integrations.get("drive", {}).get("folder_id", "")),
                google_application_credentials=_resolve_optional_path_str(
                    base_dir,
                    str(
                        integrations.get("drive", {}).get(
                            "google_application_credentials",
                            "",
                        )
                    ),
                ),
                max_files=int(integrations.get("drive", {}).get("max_files", 0)),
                batch_size=max(
                    1,
                    int(integrations.get("drive", {}).get("batch_size", 20)),
                ),
                download_max_retries=max(
                    0,
                    int(integrations.get("drive", {}).get("download_max_retries", 3)),
                ),
                download_retry_initial_delay_seconds=max(
                    0.0,
                    float(
                        integrations.get("drive", {}).get(
                            "download_retry_initial_delay_seconds",
                            0.5,
                        )
                    ),
                ),
                download_retry_max_delay_seconds=max(
                    0.0,
                    float(
                        integrations.get("drive", {}).get(
                            "download_retry_max_delay_seconds",
                            8.0,
                        )
                    ),
                ),
                download_retry_backoff_multiplier=max(
                    1.0,
                    float(
                        integrations.get("drive", {}).get(
                            "download_retry_backoff_multiplier",
                            2.0,
                        )
                    ),
                ),
                pdf_ocr_model_path=str(
                    integrations.get("drive", {}).get(
                        "pdf_ocr_model_path",
                        "model/ocr/PaddlePaddle/PP-OCRv5_mobile",
                    )
                ),
            ),
            crafters_colony=IntegrationCraftersColonySection(
                author_url=str(
                    integrations.get("crafters_colony", {}).get("author_url", "")
                ),
                max_pages=int(
                    integrations.get("crafters_colony", {}).get("max_pages", 100)
                ),
                max_articles=int(
                    integrations.get("crafters_colony", {}).get("max_articles", 0)
                ),
            ),
            openai_api_key=str(integrations.get("openai_api_key", "")),
            gemini_api_key=str(integrations.get("gemini_api_key", "")),
            gemini_requests_per_minute=max(
                0,
                int(integrations.get("gemini_requests_per_minute", 60)),
            ),
            gemini_embedding_requests_per_minute=max(
                0,
                int(
                    integrations.get(
                        "gemini_embedding_requests_per_minute",
                        integrations.get("gemini_requests_per_minute", 60),
                    )
                ),
            ),
            gemini_summary_requests_per_minute=max(
                0,
                int(
                    integrations.get(
                        "gemini_summary_requests_per_minute",
                        integrations.get("gemini_requests_per_minute", 60),
                    )
                ),
            ),
            gemini_ragas_requests_per_minute=max(
                0,
                int(
                    integrations.get(
                        "gemini_ragas_requests_per_minute",
                        integrations.get("gemini_requests_per_minute", 60),
                    )
                ),
            ),
            gemini_ragas_embedding_requests_per_minute=max(
                0,
                int(
                    integrations.get(
                        "gemini_ragas_embedding_requests_per_minute",
                        integrations.get(
                            "gemini_ragas_requests_per_minute",
                            integrations.get(
                                "gemini_embedding_requests_per_minute",
                                integrations.get("gemini_requests_per_minute", 60),
                            ),
                        ),
                    )
                ),
            ),
        ),
        model=ModelSection(
            root_dir=_resolve_path(
                base_dir,
                str(model.get("root_dir", "model")),
            ),
            llm_dir=_resolve_path(
                base_dir,
                str(model.get("llm_dir", "model/llm")),
            ),
            embedding_dir=_resolve_path(
                base_dir,
                str(model.get("embedding_dir", "model/embedding")),
            ),
            cross_encoder_dir=_resolve_path(
                base_dir,
                str(model.get("cross_encoder_dir", "model/cross-encoder")),
            ),
            ocr_dir=_resolve_path(
                base_dir,
                str(model.get("ocr_dir", "model/ocr")),
            ),
        ),
    )

    _validate_required(runtime)
    return runtime


def _validate_required(config: RuntimeConfig) -> None:
    retrieval = config.features.retrieval
    if not 0 <= retrieval.recent_message_lookback_days <= 60:
        raise ConfigLoadError("recent_message_lookback_days must be between 0 and 60")
    if not 1 <= retrieval.recent_message_max_candidates <= 16:
        raise ConfigLoadError("recent_message_max_candidates must be between 1 and 16")
    evidence = config.rag.evidence
    if not 0 <= evidence.max_additional_searches <= 2:
        raise ConfigLoadError("evidence.max_additional_searches must be between 0 and 2")
    if not 0 < evidence.budget_seconds <= 40:
        raise ConfigLoadError("evidence.budget_seconds must be in (0, 40]")
    if (evidence.review_max_characters <= 0 or evidence.final_max_contexts <= 0
            or evidence.max_output_tokens <= 0):
        raise ConfigLoadError("Evidence limits must be positive")
    if config.features.retrieval.parent_context_mode not in {"summary_preferred", "original", "verified_summary"}:
        raise ConfigLoadError("Unsupported parent_context_mode")
    if config.features.retrieval.context_max_characters < 0:
        raise ConfigLoadError("context_max_characters must be nonnegative")
    if not 1 <= config.features.retrieval.fiscal_year_start_month <= 12:
        raise ConfigLoadError("fiscal_year_start_month must be between 1 and 12")
    missing = config.required_env_missing
    if missing:
        missing_text = ", ".join(missing)
        raise ConfigLoadError(f"Missing required environment variables: {missing_text}")
