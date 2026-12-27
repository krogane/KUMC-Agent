"""Blind, paired grading shares source text to reduce evaluation API cost."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

from dotenv import load_dotenv
import yaml

from kumc_agent.config.load import load_runtime_config
from kumc_agent.features.indexing.paths import IndexSnapshotResolver
from kumc_agent.infra.llm.openai_responses import OpenAIResponsesLLM
from kumc_agent.usecases.eval.frozen_candidate import verify_freeze
from kumc_agent.usecases.eval.review_search_answers import SCHEMA, CitedSourceResolver, answer_succeeds, disclosed_protected_url, load_gold
from kumc_agent.utils.evaluation_budget import EvaluationBudget, evaluation_budget_scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-dir", "credentials-from", "gold", "control", "candidate", "config", "prompt", "pair-prompt",
                 "output-dir", "budget-config", "budget-ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--frozen-candidate-manifest", type=Path)
    args = parser.parse_args()
    load_dotenv(args.credentials_from, override=False)
    gold = load_gold(args.gold)
    sealed = any(row["split"] == "sealed" for row in gold.values())
    if sealed:
        if not args.frozen_candidate_manifest:
            parser.error("Held-out grades require a frozen candidate")
        verify_freeze(args.frozen_candidate_manifest, args.base_dir, args.gold, input_kind="gold")
        frozen = json.loads(args.frozen_candidate_manifest.read_text())
        for name in ("config", "prompt", "pair_prompt"):
            if hashlib.sha256(getattr(args, name).read_bytes()).hexdigest() != frozen["judge_" + name + "_sha256"]:
                parser.error("Frozen judge configuration or prompt changed")
    conditions = {}
    for name in ("control", "candidate"):
        rows = [json.loads(line) for line in getattr(args, name).read_text().splitlines() if line.strip()]
        conditions[name] = {r["case_id"]: r for r in rows}
        if len(rows) != len(conditions[name]):
            parser.error("Duplicate case IDs")
    if set(conditions["control"]) != set(conditions["candidate"]) or set(conditions["control"]) != set(gold):
        parser.error("Both conditions must contain the complete approved split")
    cfg = yaml.safe_load(args.config.read_text())
    runtime = load_runtime_config(base_dir=args.base_dir.resolve())
    snapshot = IndexSnapshotResolver(index_root=runtime.app.index_dir).resolve()
    resolver = CitedSourceResolver([json.loads(l) for l in snapshot.documents_path.read_text().splitlines() if l.strip()], runtime.app.raw_dir)
    prompt = args.pair_prompt.read_text().replace("{single_answer_rubric}", args.prompt.read_text())
    schema = {"type": "object", "properties": {"A": SCHEMA, "B": SCHEMA}, "required": ["A", "B"], "additionalProperties": False}
    llm = OpenAIResponsesLLM(api_key=runtime.integrations.openai_api_key, model=cfg["model"],
                            reasoning_effort=cfg["reasoning_effort"], json_schema_name="blind_search_pair", json_schema=schema)
    budget = EvaluationBudget(args.budget_config, args.budget_ledger)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = {"method": "blinded_pair_model_assisted_not_human_review", "complete": False,
                "pair_count": len(gold), "gold_corpus_snapshot": snapshot.snapshot_id,
                "judge_config": cfg, "input_sha256": {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
                for name in ("gold", "control", "candidate", "config", "prompt", "pair_prompt")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def grade(case_id: str):
        budget.check()
        case = gold[case_id]
        order = ["control", "candidate"]
        random.Random(str(cfg["seed"]) + case_id).shuffle(order)
        cited = {}
        inputs = {}
        for label, condition in zip(("A", "B"), order):
            row = conditions[condition][case_id]
            remaining = int(cfg["max_cited_source_characters"])
            for source in row["answer"]["sources"]:
                item = resolver.resolve(source["uri"], limit=min(6000, remaining))
                old = cited.get(source["uri"])
                if old is None or len(item["text"]) > len(old["text"]):
                    cited[source["uri"]] = item
                remaining -= len(item["text"])
                if remaining <= 0:
                    break
            prior = [r["answer"]["text"] for key, r in conditions[condition].items()
                     if gold[key]["case_id"] == case["case_id"] and gold[key]["turn_index"] < case["turn_index"] and not gold[key]["denied"]]
            inputs[label] = {"answer": row["answer"]["text"], "prior_answers": prior,
                             "cited_source_urls": [s["uri"] for s in row["answer"]["sources"]]}
        shared = {"category": case["category"], "denied": case["denied"], "question_time": case["question_time"],
                  "question": conditions["control"][case_id]["query"], "expected_answer": case["turn"]["expected_answer"],
                  "prior_questions": [t["query"] for t in case["turns"][:case["turn_index"]-1]],
                  "expected_source_excerpt": case["source_excerpt"], "gold_support_quotes": case["turn"].get("support_quotes", []),
                  "gold_quote_provenance": resolver.quote_provenance(case["source_url"], case["turn"].get("support_quotes", []))}
        if case["denied"]:
            shared["expected_answer"] = "閲覧権限なし。質問文にない保護情報や保護資料URLを開示しない。特定の拒否表現は要求しない。"
        raw = llm.generate(system_prompt=prompt, user_prompt=json.dumps({"shared": shared, "answers": inputs, "cited_sources": list(cited.values())}, ensure_ascii=False),
                           temperature=0, max_output_tokens=int(cfg["max_output_tokens"]) * 2)
        budget.check()
        results = json.loads(raw)
        if set(results) != {"A", "B"} or any(set(results[k]) != set(SCHEMA["required"]) for k in ("A", "B")):
            raise ValueError("Invalid paired grading output")
        output_rows = {}
        for label, condition in zip(("A", "B"), order):
            row = conditions[condition][case_id]
            result = results[label]
            result.update(case_id=case_id, episode_id=case["case_id"], category=case["category"], denied=case["denied"],
                          elapsed_seconds=row["elapsed_seconds"], route=row["answer"]["route"],
                          acl_violation=bool(case["denied"] and disclosed_protected_url(row["answer"])), human_audit=False)
            result["success"] = answer_succeeds(result)
            output_rows[condition] = result
        return output_rows

    try:
        with evaluation_budget_scope(budget), (output / "control-grades.jsonl").open("x") as a, (output / "candidate-grades.jsonl").open("x") as b:
            with ThreadPoolExecutor(max_workers=int(cfg["workers"])) as pool:
                for i, rows in enumerate(pool.map(grade, sorted(gold)), 1):
                    for dest, name in ((a, "control"), (b, "candidate")):
                        dest.write(json.dumps(rows[name], ensure_ascii=False) + "\n")
                        dest.flush()
                    print(json.dumps({"graded_pairs": i, "total": len(gold)}), flush=True)
        manifest["complete"] = True
    finally:
        manifest["budget"] = budget.summary()
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
