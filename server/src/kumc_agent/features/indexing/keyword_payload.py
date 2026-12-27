from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from typing import Callable, Mapping, Sequence
import unicodedata


KEYWORD_INDEX_SCHEMA_VERSION = 1
BM25_EPSILON = 0.25

KeywordDocument = Mapping[str, object]
KeywordTokenizer = Callable[[str, Mapping[str, object]], Sequence[str]]


def default_keyword_tokenize(
    text: str,
    metadata: Mapping[str, object],  # noqa: ARG001 - tokenizer API compatibility
) -> list[str]:
    """Tokenize without optional Japanese-language dependencies.

    This intentionally matches the whitespace fallback used by the runtime
    sparse retriever: lower-case whitespace tokens and omit symbol-only tokens.
    """

    tokens: list[str] = []
    for raw_token in (text or "").lower().split():
        token = raw_token.strip()
        if token and not _is_symbol_only(token):
            tokens.append(token)
    return tokens


def build_keyword_index_payload(
    *,
    docs: Sequence[KeywordDocument],
    k1: float,
    b: float,
    tokenize_doc: KeywordTokenizer = default_keyword_tokenize,
    corpus_name: str | None = None,
    created_at: str | None = None,
) -> dict[str, object]:
    """Build a schema-v1 keyword inverted-index payload without dependencies."""

    normalized_docs: list[dict[str, object]] = []
    doc_lengths: list[int] = []
    raw_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for doc_id, raw_doc in enumerate(docs):
        if not isinstance(raw_doc, Mapping):
            raise ValueError("Keyword index docs entry must be a mapping")
        page_content = raw_doc.get("page_content")
        metadata = raw_doc.get("metadata", {})
        if not isinstance(page_content, str):
            raise ValueError("Keyword index docs.page_content must be a string")
        if not isinstance(metadata, Mapping):
            raise ValueError("Keyword index docs.metadata must be a mapping")
        normalized_metadata = dict(metadata)
        normalized_docs.append(
            {
                "page_content": page_content,
                "metadata": normalized_metadata,
            }
        )

        raw_tokens = tokenize_doc(page_content, normalized_metadata)
        if isinstance(raw_tokens, (str, bytes)):
            raise ValueError("Keyword tokenizer must return a sequence of tokens")
        tokens: list[str] = []
        for raw_token in raw_tokens:
            if not isinstance(raw_token, str):
                raise ValueError("Keyword tokenizer returned a non-string token")
            token = raw_token.strip()
            if token:
                tokens.append(token)
        doc_lengths.append(len(tokens))
        for token, term_frequency in Counter(tokens).items():
            raw_postings[token].append((doc_id, int(term_frequency)))

    avg_doc_len = (
        float(sum(doc_lengths)) / float(len(doc_lengths))
        if doc_lengths
        else 0.0
    )
    postings = _build_postings_payload(
        postings=raw_postings,
        corpus_size=len(normalized_docs),
        avg_doc_len=avg_doc_len,
    )
    payload: dict[str, object] = {
        "schema_version": KEYWORD_INDEX_SCHEMA_VERSION,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "k1": float(k1),
        "b": float(b),
        "avg_doc_len": avg_doc_len,
        "doc_lengths": doc_lengths,
        "docs": normalized_docs,
        "postings": postings,
    }
    if corpus_name is not None:
        payload["corpus_name"] = corpus_name
    validate_keyword_index_payload(payload)
    return payload


def validate_keyword_index_payload(payload: object) -> None:
    """Validate the complete schema-v1 payload and its BM25 invariants."""

    if not isinstance(payload, dict):
        raise ValueError("Keyword index payload must be a JSON object")
    if payload.get("schema_version") != KEYWORD_INDEX_SCHEMA_VERSION:
        raise ValueError("Unsupported keyword index schema_version")

    created_at = payload.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError("Keyword index created_at must be a non-empty string")
    corpus_name = payload.get("corpus_name")
    if corpus_name is not None and (
        not isinstance(corpus_name, str) or not corpus_name.strip()
    ):
        raise ValueError("Keyword index corpus_name must be a non-empty string")

    k1 = _finite_number(payload.get("k1"), field="k1")
    b = _finite_number(payload.get("b"), field="b")
    avg_doc_len = _finite_number(
        payload.get("avg_doc_len"),
        field="avg_doc_len",
    )
    if k1 < 0.0:
        raise ValueError("Keyword index k1 must be non-negative")
    if not 0.0 <= b <= 1.0:
        raise ValueError("Keyword index b must be between 0 and 1")
    if avg_doc_len < 0.0:
        raise ValueError("Keyword index avg_doc_len must be non-negative")

    docs = payload.get("docs")
    if not isinstance(docs, list):
        raise ValueError("Keyword index docs must be a list")
    for row in docs:
        if not isinstance(row, dict):
            raise ValueError("Keyword index docs entry must be a JSON object")
        if not isinstance(row.get("page_content"), str):
            raise ValueError("Keyword index docs.page_content must be a string")
        if not isinstance(row.get("metadata"), dict):
            raise ValueError("Keyword index docs.metadata must be a JSON object")

    doc_lengths = payload.get("doc_lengths")
    if not isinstance(doc_lengths, list):
        raise ValueError("Keyword index doc_lengths must be a list")
    if len(doc_lengths) != len(docs):
        raise ValueError("Keyword index doc_lengths size must match docs")
    for value in doc_lengths:
        if not _is_plain_int(value) or value < 0:
            raise ValueError(
                "Keyword index doc_lengths entries must be non-negative integers"
            )

    expected_avg_doc_len = (
        float(sum(doc_lengths)) / float(len(doc_lengths))
        if doc_lengths
        else 0.0
    )
    if not math.isclose(
        avg_doc_len,
        expected_avg_doc_len,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("Keyword index avg_doc_len does not match doc_lengths")

    postings = payload.get("postings")
    if not isinstance(postings, dict):
        raise ValueError("Keyword index postings must be a JSON object")
    term_frequency_totals = [0] * len(docs)
    doc_frequencies: dict[str, int] = {}
    actual_idfs: dict[str, float] = {}
    for token, row in postings.items():
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Keyword index posting token must be a non-empty string")
        if not isinstance(row, dict):
            raise ValueError("Keyword index posting row must be a JSON object")
        idf = _finite_number(row.get("idf"), field=f"postings[{token!r}].idf")
        entries = row.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Keyword index posting entries must be a non-empty list")
        seen_doc_ids: set[int] = set()
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError(
                    "Keyword index posting entry must be [doc_id, term_frequency]"
                )
            doc_id, term_frequency = entry
            if not _is_plain_int(doc_id) or not _is_plain_int(term_frequency):
                raise ValueError("Keyword index posting values must be integers")
            if doc_id < 0 or doc_id >= len(docs):
                raise ValueError("Keyword index posting doc_id is out of range")
            if term_frequency <= 0:
                raise ValueError("Keyword index term_frequency must be positive")
            if doc_id in seen_doc_ids:
                raise ValueError("Keyword index posting contains a duplicate doc_id")
            seen_doc_ids.add(doc_id)
            term_frequency_totals[doc_id] += term_frequency
        doc_frequencies[token] = len(entries)
        actual_idfs[token] = idf

    if term_frequency_totals != doc_lengths:
        raise ValueError("Keyword index postings do not match doc_lengths")
    expected_idfs = _expected_idfs(
        doc_frequencies=doc_frequencies,
        corpus_size=len(docs),
    )
    for token, expected_idf in expected_idfs.items():
        if not math.isclose(
            actual_idfs[token],
            expected_idf,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("Keyword index posting idf is inconsistent")

    try:
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Keyword index payload is not strict JSON") from exc


def _build_postings_payload(
    *,
    postings: Mapping[str, Sequence[tuple[int, int]]],
    corpus_size: int,
    avg_doc_len: float,
) -> dict[str, dict[str, object]]:
    if not postings or avg_doc_len <= 0.0:
        return {}
    doc_frequencies = {
        token: len(entries)
        for token, entries in postings.items()
        if entries
    }
    idfs = _expected_idfs(
        doc_frequencies=doc_frequencies,
        corpus_size=corpus_size,
    )
    return {
        token: {
            "idf": idfs[token],
            "entries": [[doc_id, term_frequency] for doc_id, term_frequency in entries],
        }
        for token, entries in postings.items()
        if entries
    }


def _expected_idfs(
    *,
    doc_frequencies: Mapping[str, int],
    corpus_size: int,
) -> dict[str, float]:
    if not doc_frequencies:
        return {}
    raw_idfs: dict[str, float] = {}
    negative_tokens: list[str] = []
    for token, doc_frequency in doc_frequencies.items():
        value = math.log(corpus_size - doc_frequency + 0.5) - math.log(
            doc_frequency + 0.5
        )
        raw_idfs[token] = value
        if value < 0.0:
            negative_tokens.append(token)
    average_idf = sum(raw_idfs.values()) / float(len(raw_idfs))
    epsilon = BM25_EPSILON * average_idf
    for token in negative_tokens:
        raw_idfs[token] = epsilon
    return raw_idfs


def _finite_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Keyword index {field} must be a number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"Keyword index {field} must be finite")
    return normalized


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_symbol_only(text: str) -> bool:
    has_visible = False
    for character in text:
        if character.isspace():
            continue
        has_visible = True
        if unicodedata.category(character).startswith(("L", "N", "M")):
            return False
    return has_visible
