"""Retrieval-only diagnostics on a frozen snapshot, with no answer-cache reuse.

Targets are evidence hypotheses supplied by the evaluator, not adjudicated gold.
This runner bypasses routing intentionally to hold the resolved query constant.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import resource
import sys
import time

from dotenv import load_dotenv
import yaml

from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.utils.reference_time import parse_reference_time, reference_time
from kumc_agent.utils.reproducibility import capture_runtime_inventory, fingerprint


def _target_hit(chunk, target):
    metadata = chunk.metadata
    document_match = (not target.get("document_ids")
                      or chunk.document_id in target["document_ids"])
    file_match = (not target.get("file_ids")
                  or metadata.get("drive_file_id") in target["file_ids"])
    channel_match = (not target.get("channel_ids")
                     or metadata.get("channel_id") in target["channel_ids"])
    terms_match = all(term in chunk.text for term in target.get("required_terms", []))
    return document_match and file_match and channel_match and terms_match


def _coverage(chunks, targets):
    return [any(_target_hit(chunk, target) for chunk in chunks) for target in targets]


class _QueryEmbeddingCache:
    def __init__(self, inner):
        self.inner = inner
        self.queries = {}

    def embed_query(self, text):
        if text not in self.queries:
            self.queries[text] = self.inner.embed_query(text)
        return self.queries[text].copy()

    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--credentials-from", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--variants", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.base_dir.resolve() == args.credentials_from.resolve().parent:
        parser.error("Use an isolated evaluation directory")
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    variants = yaml.safe_load(args.variants.read_text())["variants"]
    for case in cases:
        parse_reference_time(case["question_time"])
        if not case.get("access_context") or not case.get("targets"):
            parser.error("Every case needs explicit access_context and evidence targets")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    load_dotenv(args.credentials_from, override=False)
    runtime = build_runtime_context(base_dir=args.base_dir.resolve())
    service = runtime.chat_answer._rag_service
    baseline = service._config
    service._retrieval._embedder = _QueryEmbeddingCache(service._retrieval._embedder)
    manifest = {
        "inventory": capture_runtime_inventory(args.base_dir),
        "cases_sha256": fingerprint(cases), "variants_sha256": fingerprint(variants),
        "variants": variants,
        "human_adjudicated": all(c.get("gold_status") == "approved_by_user" for c in cases),
        "historical_replay": False,
        "routing_bypassed": True, "query_embeddings_reused": True,
        "scope": "development_evidence_presence_not_answer_accuracy",
        "timing": "in-process; initial candidate calls cold; later calls warm; not production p95",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    try:
        with (output / "results.jsonl").open("x") as dest:
            for case in cases:
                access = AccessContext.from_mapping(case["access_context"])
                with reference_time(parse_reference_time(case["question_time"])), service._retrieval.snapshot_context() as snapshot:
                    for variant in variants:
                        service._config = replace(baseline, **variant["changes"])
                        start = time.perf_counter()
                        result = service._retrieve_chunks(query=case["query"], recency_mode="off", access_context=access,
                                                          excluded_source_types=None)
                        retrieved_at = time.perf_counter()
                        contexts = service._rank_and_select_chunks(
                            query=case["query"], chunks=list(result.chunks), recency_mode="off",
                            force_fast_mode=False, access_context=access,
                            query_vector=result.query_vector, snapshot=snapshot,
                        )
                        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        context_characters = sum(len(service._generation._chunk_to_context(c)) + 24 for c in contexts)
                        if service._config.context_max_characters:
                            assert context_characters <= service._config.context_max_characters
                        row = {
                            "case_id": case["case_id"], "variant": variant["name"],
                            "snapshot_id": snapshot.snapshot_id,
                            "candidate_count": len(result.chunks), "context_count": len(contexts),
                            "candidate_target_hits": _coverage(result.chunks, case["targets"]),
                            "context_target_hits": _coverage(contexts, case["targets"]),
                            "top5_target_hits": _coverage(result.chunks[:5], case["targets"]),
                            "context_characters": context_characters,
                            "retrieval_seconds": retrieved_at - start,
                            "selection_seconds": time.perf_counter() - retrieved_at,
                            "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
                            "candidates": [asdict(c) for c in result.chunks],
                            "contexts": [asdict(c) for c in contexts],
                        }
                        dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                        dest.flush()
                        print(json.dumps({k: row[k] for k in ("case_id", "variant", "candidate_target_hits", "context_target_hits")}), flush=True)
    finally:
        service._config = baseline
        runtime.close()


if __name__ == "__main__":
    main()
