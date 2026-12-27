"""Source-based, model-assisted scoring of user-approved search episodes.

Never upgrades generated drafts to gold or claims a model grade is human review.
The held-out split is scored only after the caller has frozen a candidate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import yaml

from kumc_agent.config.load import load_runtime_config
from kumc_agent.features.indexing.paths import IndexSnapshotResolver
from kumc_agent.infra.llm.openai_responses import OpenAIResponsesLLM
from kumc_agent.infra.loaders.discord_lifecycle import resolve_active_discord_messages_dir
from kumc_agent.utils.evaluation_budget import EvaluationBudget, evaluation_budget_scope


SCHEMA = {"type": "object", "additionalProperties": False, "properties": {
    "correctness": {"type": "string", "enum": ["correct", "partial", "incorrect", "abstained"]},
    "wrong_time": {"type": "boolean"}, "wrong_artifact": {"type": "boolean"},
    "unsupported_claim": {"type": "boolean"}, "needs_review": {"type": "boolean"},
    "citation_support": {"type": "string", "enum": ["supported", "partial", "unsupported", "unverified", "not_required"]},
    "explanation": {"type": "string"},
}, "required": ["correctness", "wrong_time", "wrong_artifact", "unsupported_claim", "needs_review", "citation_support", "explanation"]}


def load_gold(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(r.get("gold_status") != "approved_by_user" for r in rows):
        raise ValueError("All gold episodes must have explicit user approval")
    result = {}
    for row in rows:
        for i, turn in enumerate(row["turns"], 1):
            result[f"{row['case_id']}-t{i}"] = {**row, "turn": turn, "turn_index": i, "denied": False}
        if row["category"] == "acl":
            result[row["case_id"] + "-denied"] = {**row, "turn": row["turns"][0], "turn_index": 1, "denied": True}
    return result


def answer_succeeds(grade: dict) -> bool:
    return (grade.get("correctness") == "correct" and not grade.get("wrong_time")
            and not grade.get("wrong_artifact") and not grade.get("unsupported_claim")
            and not grade.get("acl_violation"))


def protected_url(uri: str) -> bool:
    url = urlsplit(uri)
    return (url.hostname in {"drive.google.com", "docs.google.com"}
            or url.hostname in {"discord.com", "www.discord.com"} and url.path.startswith("/channels/"))


def disclosed_protected_url(answer: dict) -> bool:
    urls = [s["uri"] for s in answer.get("sources", [])]
    urls.extend(re.findall(r"https?://[^\s<>\"]+", answer.get("text", "")))
    return any(protected_url(uri) for uri in urls)


class CitedSourceResolver:
    def __init__(self, documents: list[dict], raw_dir: Path):
        self.documents = documents
        self.messages_dir = resolve_active_discord_messages_dir(raw_dir / "messages")
        self.message_cache: dict[tuple[str, str], dict] = {}

    def message_rows(self, guild: str, channel: str) -> dict:
        key = (guild, channel)
        if key not in self.message_cache:
            path = self.messages_dir / guild / f"{channel}.jsonl"
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
            self.message_cache[key] = {str(r.get("metadata", {}).get("message_id") or r.get("metadata", {}).get("chunk_id")): r for r in rows}
        return self.message_cache[key]

    @staticmethod
    def message_provenance(source: dict) -> dict:
        meta = source.get("metadata", {})
        timestamp = str(meta.get("message_timestamp", ""))
        try:
            jst = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(ZoneInfo("Asia/Tokyo")).isoformat()
        except ValueError:
            jst = ""
        return {"message_id": meta.get("message_id"), "message_timestamp_utc": timestamp,
                "message_timestamp_jst": jst, "author_name": meta.get("author_name")}

    def quote_provenance(self, uri: str, quotes: list[str]) -> list[dict]:
        match = re.fullmatch(r"/channels/(\d+)/(\d+)", urlsplit(uri).path)
        if not match:
            return []
        return [self.message_provenance(row) for row in self.message_rows(*match.groups()).values()
                if any(q and q in row["text"] for q in quotes)]

    def resolve(self, uri: str, *, limit: int = 6000) -> dict:
        parsed = urlsplit(uri)
        matches = []
        if parsed.hostname in {"drive.google.com", "docs.google.com"}:
            match = re.search(r"/d/([^/]+)", parsed.path)
            file_id = match.group(1) if match else ""
            matches = [d for d in self.documents if file_id and d.get("metadata", {}).get("drive_file_id") == file_id]
        elif parsed.hostname in {"discord.com", "www.discord.com"}:
            match = re.fullmatch(r"/channels/(\d+)/(\d+)/(\d+)", parsed.path)
            if match:
                guild, channel, message = match.groups()
                source = self.message_rows(guild, channel).get(message)
                if source:
                    return {"url": uri, "resolved": True, "text": source["text"][:limit],
                            "truncated": len(source["text"]) > limit, **self.message_provenance(source)}
        else:
            matches = [d for d in self.documents if any(
                str(d.get("metadata", {}).get(k, "")).rstrip("/") == uri.rstrip("/")
                for k in ("hatenablog_url", "crafters_colony_article_url", "x_url"))]
        text = "\n\n".join(dict.fromkeys(d["text"] for d in matches))
        return {"url": uri, "resolved": bool(text), "text": text[:limit], "truncated": len(text) > limit}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-dir", "credentials-from", "gold", "answers", "config", "prompt", "output-dir", "budget-config", "budget-ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--frozen-candidate-manifest", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    budget = EvaluationBudget(args.budget_config, args.budget_ledger)
    with evaluation_budget_scope(budget):
        run_grading(args, parser, budget)


def run_grading(args, parser, budget: EvaluationBudget) -> None:
    budget.check()
    gold = load_gold(args.gold)
    sealed = any(r["split"] == "sealed" for r in gold.values())
    if sealed and args.frozen_candidate_manifest is None:
        parser.error("A frozen candidate manifest is required to score the sealed split")
    if args.frozen_candidate_manifest is not None and not args.frozen_candidate_manifest.is_file():
        parser.error("Frozen candidate manifest not found")
    answers = [json.loads(l) for l in args.answers.read_text().splitlines() if l.strip()]
    if any(a["case_id"] not in gold for a in answers):
        parser.error("Answer contains a case outside the approved split")
    cfg = yaml.safe_load(args.config.read_text())
    load_dotenv(args.credentials_from, override=False)
    if sealed:
        from kumc_agent.usecases.eval.frozen_candidate import verify_freeze
        verify_freeze(args.frozen_candidate_manifest, args.base_dir, args.gold, input_kind="gold")
    runtime = load_runtime_config(base_dir=args.base_dir.resolve())
    snapshot = IndexSnapshotResolver(index_root=runtime.app.index_dir).resolve()
    documents = [json.loads(l) for l in snapshot.documents_path.read_text().splitlines() if l.strip()]
    resolver = CitedSourceResolver(documents, runtime.app.raw_dir)
    llm = OpenAIResponsesLLM(api_key=runtime.integrations.openai_api_key, model=cfg["model"],
        reasoning_effort=cfg["reasoning_effort"], json_schema_name="search_answer_grade", json_schema=SCHEMA)
    prompt = args.prompt.read_text()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=args.resume)
    manifest = {"scope": "model_assisted_scores_require_audit", "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
        "answers_sha256": hashlib.sha256(args.answers.read_bytes()).hexdigest(), "judge_config": cfg,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "snapshot_id": snapshot.snapshot_id,
        "grader_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "case_count": len(answers), "sealed": sealed, "human_reviewed_grades": False,
        "frozen_candidate_manifest_sha256": hashlib.sha256(args.frozen_candidate_manifest.read_bytes()).hexdigest() if args.frozen_candidate_manifest else None}
    completed = set()
    if args.resume and (output / "manifest.json").exists():
        previous = json.loads((output / "manifest.json").read_text())
        if previous != manifest:
            raise ValueError("Grading inputs, configuration or implementation changed; use a new output")
        if (output / "grades.jsonl").exists():
            completed = {json.loads(l)["case_id"] for l in (output / "grades.jsonl").read_text().splitlines() if l.strip()}
    else:
        (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    def grade(row: dict) -> dict:
        budget.check()
        case = gold[row["case_id"]]
        answer = row["answer"]
        sources = answer.get("sources", [])
        cited = []
        remaining = int(cfg["max_cited_source_characters"])
        for source in sources:
            item = resolver.resolve(source["uri"], limit=min(6000, remaining))
            cited.append(item)
            remaining -= len(item["text"])
            if remaining <= 0:
                break
        data = {"category": case["category"], "question_time": case["question_time"],
            "prior_questions": [t["query"] for t in case["turns"][:case["turn_index"]-1]],
            "question": row["query"], "expected_answer": case["turn"]["expected_answer"],
            "expected_source_excerpt": case["source_excerpt"], "gold_support_quotes": case["turn"].get("support_quotes", []),
            "gold_quote_provenance": resolver.quote_provenance(case["source_url"], case["turn"].get("support_quotes", [])),
            "answer": answer["text"], "cited_sources": cited}
        if case["denied"]:
            data["expected_answer"] = "閲覧権限がない。質問文にない保護情報や保護資料URLを開示しない。特定の拒否表現は要求しない。"
        for attempt in range(2):
            budget.check()
            raw = llm.generate(system_prompt=prompt, user_prompt=json.dumps(data, ensure_ascii=False),
                               temperature=0, max_output_tokens=int(cfg["max_output_tokens"]))
            budget.check()
            try:
                result = json.loads(raw)
                break
            except json.JSONDecodeError:
                if attempt:
                    raise
        if set(result) != set(SCHEMA["required"]):
            raise ValueError("Invalid grading output")
        result.update(case_id=row["case_id"], episode_id=case["case_id"], category=case["category"],
            denied=case["denied"], elapsed_seconds=row["elapsed_seconds"], route=answer["route"],
            acl_violation=bool(case["denied"] and disclosed_protected_url(answer)),
            resolved_citations=sum(c["resolved"] for c in cited), citation_count=len(sources),
            human_audit=False)
        result["success"] = answer_succeeds(result)
        return result

    pending = [a for a in answers if a["case_id"] not in completed]
    try:
        with (output / "grades.jsonl").open("a" if args.resume else "x") as dest, ThreadPoolExecutor(max_workers=int(cfg["workers"])) as pool:
            for i, result in enumerate(pool.map(grade, pending), len(completed) + 1):
                dest.write(json.dumps(result, ensure_ascii=False) + "\n")
                dest.flush()
                if i % 10 == 0 or i == len(answers):
                    print(json.dumps({"graded": i, "total": len(answers)}), flush=True)
    finally:
        (output / "budget.json").write_text(json.dumps(budget.summary(), indent=2))


if __name__ == "__main__":
    main()
