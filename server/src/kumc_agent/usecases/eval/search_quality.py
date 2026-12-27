"""Run grouped search cases against an explicitly isolated runtime directory.

Outputs are evidence for review, not an automatically adjudicated accuracy score.
No Discord frontend or index scheduler is started. Credentials are loaded from
the existing project into process memory, never copied into the evaluation run.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

from dotenv import load_dotenv

from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.config.load import load_runtime_config
from kumc_agent.usecases.chat.entry import ChatEntryRequest
from kumc_agent.utils.reproducibility import capture_runtime_inventory, fingerprint
from kumc_agent.utils.reference_time import parse_reference_time
from kumc_agent.utils.evaluation_budget import EvaluationBudget, evaluation_budget_scope


def load_cases(path: Path) -> list[dict[str, object]]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for case in cases:
        for name in ("case_id", "episode_id", "query", "evaluation_mode", "question_time"):
            if not isinstance(case.get(name), str) or not case[name].strip():
                raise ValueError(f"Every case requires a nonempty {name}")
        if case["case_id"] in seen:
            raise ValueError("Duplicate case ID")
        parse_reference_time(case["question_time"])
        seen.add(case["case_id"])
        if not isinstance(case.get("access_context"), dict):
            raise ValueError("Explicit evaluation access_context is required")
        if case["evaluation_mode"] != "current_snapshot":
            raise ValueError("This runner supports current_snapshot only; it cannot replay historical time")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--credentials-from", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--budget-config", required=True, type=Path)
    parser.add_argument("--budget-ledger", required=True, type=Path)
    parser.add_argument("--native-budget-config", type=Path)
    parser.add_argument("--frozen-candidate-manifest", type=Path)
    args = parser.parse_args()
    if args.base_dir.resolve() == args.credentials_from.resolve().parent:
        parser.error("Use an isolated base directory, not the production/project root")
    cases = load_cases(args.cases)
    load_dotenv(args.credentials_from, override=False)
    if any(case["case_id"].startswith("sealed-") for case in cases):
        if args.frozen_candidate_manifest is None:
            parser.error("Sealed cases require a frozen candidate manifest")
        from kumc_agent.usecases.eval.frozen_candidate import verify_freeze
        verify_freeze(args.frozen_candidate_manifest, args.base_dir, args.cases, input_kind="cases")
    budget = EvaluationBudget(args.budget_config, args.budget_ledger)
    budget.check()
    config = load_runtime_config(base_dir=args.base_dir.resolve())
    if config.integrations.openclaw.enabled and args.native_budget_config is None:
        parser.error("Native OpenClaw requires --native-budget-config")
    if config.rag.routing.provider != "openai" or any(
        profile.provider != "openai" for profile in
        (config.rag.generation.rag, config.rag.generation.no_rag, config.rag.generation.refusal)
    ):
        parser.error("Budgeted answer evaluation requires OpenAI generation and routing")
    with evaluation_budget_scope(budget):
        transport = nullcontext()
        if config.integrations.openclaw.enabled:
            from kumc_agent.usecases.eval.native_budget_transport import NativeBudgetTransport
            transport = NativeBudgetTransport(budget, args.native_budget_config, config.integrations.openai_api_key)
        with transport:
            run_evaluation(args, cases, budget)


def run_evaluation(args, cases: list[dict], budget: EvaluationBudget) -> None:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(filename=output / "execution.log", level=logging.INFO)
    inventory = capture_runtime_inventory(args.base_dir)
    run_id = uuid4().hex
    manifest = {
        "run_id": run_id, "started_at": datetime.now(timezone.utc).isoformat(),
        "cases_sha256": fingerprint(cases), "case_count": len(cases),
        "inventory": inventory, "accuracy_scored": False,
        "historical_replay": False, "answer_cache": False,
        "scope": "current_snapshot_with_explicit_test_identity", "budget_before": budget.summary(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    runtime = build_runtime_context(base_dir=args.base_dir.resolve())
    completed = 0
    current_case = None
    try:
        with (output / "answers.jsonl").open("x") as destination:
            for case in cases:
                current_case = case["case_id"]
                budget.check()
                start = time.perf_counter()
                answer = runtime.chat_entry.execute(ChatEntryRequest(
                    question_time=parse_reference_time(case["question_time"]),
                    query=case["query"],
                    access_context=AccessContext.from_mapping(case["access_context"]),
                    history_scope=f"evaluation:{run_id}:{case['episode_id']}",
                ))
                row = {
                    "run_id": run_id, "case_id": case["case_id"],
                    "episode_id": case["episode_id"], "question_time": case["question_time"],
                    "query": case["query"], "elapsed_seconds": time.perf_counter() - start,
                    "answer": asdict(answer),
                }
                budget.check()
                if runtime.config.integrations.openclaw.enabled and answer.metadata.get("openclaw_fallback"):
                    (output / "invalid-native-answer.json").write_text(json.dumps(row, ensure_ascii=False))
                    raise RuntimeError("native_route_fell_back")
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
                destination.flush()
                completed += 1
                print(json.dumps({"case_id": case["case_id"], "request_id": answer.metadata.get("request_id"),
                                  "route": answer.route}, ensure_ascii=False), flush=True)
    except Exception as exc:
        manifest["stop_reason"] = budget.summary()["stop_reason"] or str(exc)[:120] or type(exc).__name__
        manifest["invalid_case_id"] = current_case
        raise
    finally:
        runtime.close()
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["completed_count"] = completed
        manifest["complete"] = completed == len(cases)
        manifest["budget_after"] = budget.summary()
        transport = getattr(budget, "native_transport", None)
        manifest["native_budgeted_requests"] = transport.requests if transport else 0
        manifest["search_trace_path"] = str(runtime.config.ops.search_trace_path)
        (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
