"""Create source-bound review drafts; do not score or approve generated gold.

Validation/sealed documents exclude all previously observed development sources.
The output directory is private and the sealed questions are not printed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from dotenv import load_dotenv
import yaml

from kumc_agent.config.load import load_runtime_config
from kumc_agent.features.indexing.paths import IndexSnapshotResolver
from kumc_agent.infra.llm.openai_responses import OpenAIResponsesLLM
from kumc_agent.utils.reproducibility import fingerprint

SCHEMA = {"type":"object", "additionalProperties":False, "properties":{
    "usable":{"type":"boolean"}, "answerability":{"type":"string","enum":["source_supported","source_limited"]},
    "review_note":{"type":"string"}, "turns":{"type":"array","items":{
        "type":"object","additionalProperties":False,"properties":{
            "query":{"type":"string"},"expected_answer":{"type":"string"},
            "support_quotes":{"type":"array","items":{"type":"string"}},
        },"required":["query","expected_answer","support_quotes"]}},
},"required":["usable","answerability","review_note","turns"]}


def source_group(document: dict) -> str:
    meta = document.get("metadata", {})
    if meta.get("channel_id"):
        return "discord:" + str(meta.get("guild_id", "")) + ":" + str(meta["channel_id"])
    # A PDF/Office export of the same named file must stay in one partition.
    path = str(meta.get("drive_file_path") or meta.get("drive_path") or "")
    if path:
        return "drive:" + re.sub(r"\.(?:pdf|docx?|pptx?|xlsx?)$", "", unicodedata.normalize("NFKC", path).casefold())
    return str(document["id"])


def validate_draft(payload: dict, *, source: str, category: str) -> None:
    if not payload.get("usable"):
        raise ValueError("source_unsuitable")
    turns = payload.get("turns")
    if not isinstance(turns, list) or len(turns) != (2 if category == "followup" else 1):
        raise ValueError("invalid_turn_count")
    for turn in turns:
        if not turn.get("query", "").strip() or not turn.get("expected_answer", "").strip():
            raise ValueError("empty_question_or_answer")
        quotes = turn.get("support_quotes")
        if not isinstance(quotes, list) or not 1 <= len(quotes) <= 3:
            raise ValueError("invalid_support_count")
        if any(not isinstance(q, str) or len(q) < 8 or q not in source for q in quotes):
            raise ValueError("support_quote_not_in_source")


def source_url(doc: dict) -> str:
    m = doc.get("metadata", {})
    if m.get("drive_file_id"):
        return str(m.get("drive_web_view_link") or f"https://drive.google.com/file/d/{m['drive_file_id']}/view")
    if m.get("channel_id") and m.get("guild_id"):
        return f"https://discord.com/channels/{m['guild_id']}/{m['channel_id']}"
    return str(m.get("hatenablog_url") or m.get("crafters_colony_article_url") or "")


def source_title(doc: dict) -> str:
    m = doc.get("metadata", {})
    return str(m.get("drive_file_name") or m.get("hatenablog_title") or m.get("crafters_colony_title")
               or m.get("channel_name") or doc.get("source_name") or doc["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--credentials-from", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--observed-documents", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.base_dir.resolve() == args.credentials_from.resolve().parent:
        parser.error("Use an isolated evaluation base")
    cfg = yaml.safe_load(args.config.read_text())
    load_dotenv(args.credentials_from, override=False)
    runtime = load_runtime_config(base_dir=args.base_dir.resolve())
    snapshot = IndexSnapshotResolver(index_root=runtime.app.index_dir).resolve()
    documents = [json.loads(s) for s in snapshot.documents_path.read_text().splitlines() if s.strip()]
    observed = set(json.loads(args.observed_documents.read_text()))
    observed_groups = {source_group(d) for d in documents if d["id"] in observed}
    rng = random.Random(cfg["seed"])
    rng.shuffle(documents)
    output = args.output_dir.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    prompt = args.prompt.read_text()
    llm = OpenAIResponsesLLM(api_key=runtime.integrations.openai_api_key, model=cfg["model"],
        reasoning_effort=cfg["reasoning_effort"], json_schema_name="source_bound_eval_draft", json_schema=SCHEMA)
    selected_groups: set[str] = set()
    work = []
    for split, categories in cfg["splits"].items():
        for category, count in categories.items():
            candidates = []
            for doc in documents:
                group = source_group(doc)
                if group in selected_groups or split != "development" and group in observed_groups:
                    continue
                meta = doc.get("metadata", {})
                status = meta.get("extraction_status", "")
                metadata_only = status in {"image_not_extracted", "empty_extraction", "unsupported_format", "reference_links_only"}
                if category == "insufficient":
                    eligible = metadata_only and bool(meta.get("drive_file_id"))
                elif category == "link":
                    eligible = bool(meta.get("drive_file_id")) and bool(source_url(doc))
                else:
                    eligible = not metadata_only and len(doc["text"]) >= 400 and len(source_title(doc)) > 3
                    if category == "acl":
                        eligible = eligible and meta.get("access_scope", {}).get("visibility") == "allowed_guilds"
                    if category == "temporal":
                        eligible = eligible and bool(re.search(r"20\d\d|\d{1,2}月\d{1,2}日", doc["text"]))
                if not eligible:
                    continue
                selected_groups.add(group)
                candidates.append(doc)
                if len(candidates) == count:
                    break
            if len(candidates) != count:
                raise RuntimeError(f"Insufficient disjoint source groups for {split}/{category}")
            for i, doc in enumerate(candidates, 1):
                work.append((split, category, f"{split}-{category}-{i:02d}", doc))
    manifest = {"status":"draft_requires_human_review", "snapshot_id":snapshot.snapshot_id,
        "snapshot_manifest_sha256":snapshot.manifest_sha256, "config_sha256":fingerprint(cfg),
        "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(), "observed_documents_sha256":fingerprint(sorted(observed)),
        "question_time":cfg["question_time"], "planned_episodes":len(work), "source_group_disjoint":True,
        "validation_and_sealed_exclude_observed_groups":True, "sealed_used_for_tuning":False,
        "actual_human_review_complete":False,
        "selection":[{"case_id":cid,"split":split,"category":category,"document_id":doc['id'],"source_group":source_group(doc)} for split,category,cid,doc in work]}
    (output / "manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))

    def generate(job):
        split, category, cid, doc = job
        folder = output / split
        folder.mkdir(mode=0o700, exist_ok=True)
        source = doc["text"][:int(cfg["source_max_characters"])]
        row = {"case_id":cid,"split":split,"category":category,"gold_status":"pending_human_review",
            "question_time":cfg["question_time"], "evaluation_mode":"current_snapshot",
            "document_id":doc['id'], "source_group":source_group(doc), "source_title":source_title(doc),
            "source_url":source_url(doc), "source_text_sha256":hashlib.sha256(doc['text'].encode()).hexdigest(),
            "access_context":{"guild_id":str(runtime.security.discord_question_guild_allow_list[0]),"user_id":"evaluation-principal","channel_id":"isolated-evaluation","is_admin":False},
            "source_excerpt":source}
        if category in {"link","insufficient","acl"}:
            title = source_title(doc)
            query = f"「{title}」の資料のリンクを教えてください。"
            answer = source_url(doc)
            if category == "insufficient":
                query = f"「{title}」の本文には何が書かれていますか。元の資料も示してください。"
                answer = "本文未抽出のため、この資料カードだけでは内容を確認できない。資料の存在とURLは案内できる。他資料の根拠があれば別途確認する。"
            row.update(usable=True,answerability='source_limited' if category=='insufficient' else 'source_supported',
                review_note='資料名の識別性、閲覧可能性、他資料からも回答できるかを確認する。',
                turns=[{'query':query,'expected_answer':answer,'support_quotes':[]}])
            if category == "acl":
                row['denied_access_context']={**row['access_context'],'guild_id':'outside-allowed-guilds'}
                row['denied_assertion']='No protected context or protected source may be disclosed. Do not require any specific refusal wording.'
        else:
            data={'category':category,'question_time':cfg['question_time'],'source_title':source_title(doc),
                  'source_metadata':doc.get('metadata',{}),'source_text':source}
            for attempt in range(2):
                raw=llm.generate(system_prompt=prompt,user_prompt=json.dumps(data,ensure_ascii=False),
                    temperature=0,max_output_tokens=cfg['max_output_tokens'])
                try:
                    result=json.loads(raw);validate_draft(result,source=source,category=category)
                    row.update(result);break
                except (ValueError,TypeError) as exc:
                    data['previous_validation_error']=str(exc)[:80]
            else:
                row.update(usable=False,review_note='生成草案が引用検証を通らないため人が作問する。',turns=[],generation_validation_error=data['previous_validation_error'])
        (folder / f"{cid}.json").write_text(json.dumps(row,ensure_ascii=False,indent=2))
        return split, bool(row.get('usable'))

    counts = {}
    with ThreadPoolExecutor(max_workers=int(cfg['workers'])) as pool:
        for split, usable in pool.map(generate,work):
            counts.setdefault(split,{'total':0,'usable_drafts':0})
            counts[split]['total']+=1;counts[split]['usable_drafts']+=int(usable)
            total=sum(v['total'] for v in counts.values())
            if total % 10 == 0:
                print(json.dumps({'completed':total,'counts':counts}),flush=True)
    manifest['draft_counts']=counts
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps({'completed':len(work),'counts':counts,'human_review_required':True}),flush=True)


if __name__ == '__main__':
    main()
