"""Resolve explicit event/publication periods without using modification dates."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re
import unicodedata

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.infra.indexing.event_metadata import infer_event_metadata
from kumc_agent.utils.reference_time import reference_now


@dataclass(frozen=True)
class TemporalIntent:
    event_type: str
    field: str
    years: tuple[int, ...]
    recruitment_years: tuple[int, ...] = ()

    def description(self) -> str:
        values = "・".join(map(str, self.years))
        if self.event_type == "encyclopedia":
            recruiting = "・".join(map(str, self.recruitment_years))
            return (f"質問が指定するサークル大百科の発行対象: {values}年春"
                    + (f"（募集年度は{recruiting}年度）" if recruiting else ""))
        return f"質問が指定する11月祭（NF）の開催年: {values}年"


def resolve_temporal_intent(query: str, *, fiscal_start_month: int = 4,
                            publication_year_offset: int = 1) -> TemporalIntent | None:
    text = unicodedata.normalize("NFKC", query).casefold()
    event = "encyclopedia" if "サークル大百科" in text else "nf" if re.search(r"(?<![a-z])nf(?![a-z])|11月祭", text) else ""
    if not event:
        return None
    now = reference_now()
    is_fiscal = "年度" in text
    year = now.year - (now.month < fiscal_start_month) if is_fiscal else now.year
    explicit = tuple(sorted({int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", text)}))
    if event == "nf":
        short = {2000 + int(y) for y in re.findall(r"(?<!\d)(\d{2})\s*nf", text)}
        explicit = tuple(sorted(set(explicit) | short))
    if not explicit:
        offset = next((offset for words, offset in (
            (("一昨年", "おととし"), -2), (("昨年", "去年", "前年"), -1),
            (("来年", "翌年"), 1), (("今年", "本年", "本年度"), 0),
        ) if any(word in text for word in words)), None)
        if offset is None:
            # Only an explicitly upcoming preparation question gets the current
            # NF year. Historical comparisons and December's next-event ambiguity
            # retain unknown scope rather than inheriting this year's metadata.
            if (event == "nf" and now.month <= 11
                    and re.search(r"(?:nf|11月祭)(?:に向けて|の準備|までに)", text)
                    and not re.search(r"過去|以前|振り返|当時|歴代", text)):
                offset = 0
            else:
                return None
        explicit = (year + offset,)
    if event == "encyclopedia":
        # If both recruitment and publication dates are written, preserve their
        # separate meaning; never increment an explicitly stated publication year.
        stated_publication = tuple(sorted({int(y) for y in re.findall(r"(20\d{2})年?\s*春", text)}))
        recruiting = tuple(sorted({int(y) for y in re.findall(r"(20\d{2})年度", text)}))
        if stated_publication:
            return TemporalIntent(event, "publication_year", stated_publication, recruiting)
        if is_fiscal:
            return TemporalIntent(event, "publication_year", tuple(y + publication_year_offset for y in explicit), explicit)
        return TemporalIntent(event, "publication_year", explicit)
    return TemporalIntent(event, "event_year", explicit)


def enrich_temporal_metadata(chunk: Chunk) -> Chunk:
    metadata = dict(chunk.metadata or {})
    if not metadata.get("event_year_status"):
        hints = infer_event_metadata(
            name=str(metadata.get("drive_file_name") or ""),
            path=str(metadata.get("drive_file_path") or metadata.get("channel_name") or ""),
        )
        metadata.update(hints)
    return replace(chunk, metadata=metadata)


def temporal_relation(chunk: Chunk, intent: TemporalIntent) -> str:
    metadata = enrich_temporal_metadata(chunk).metadata
    # Applicability needs evidence separate from the year in a filename/folder.
    # A document may be reused in a later edition without being renamed.
    applicable = metadata.get("applicable_years")
    if (metadata.get("applicability_evidence") and isinstance(applicable, list)
            and metadata.get("event_type") == intent.event_type
            and any(isinstance(year, int) and year in intent.years for year in applicable)):
        return "match"
    if metadata.get("event_year_status") == "conflict":
        return "conflict"
    source_event = metadata.get("event_type")
    if intent.event_type == "nf" and source_event != "nf":
        return "unknown"
    if intent.event_type == "encyclopedia" and source_event not in {"encyclopedia", "welcome"}:
        return "unknown"
    year = metadata.get(intent.field)
    if not isinstance(year, int):
        return "unknown"
    if year in intent.years:
        return "match"
    return "mismatch" if metadata.get("event_year_status") == "verified" else "different_origin"


def order_temporal_candidates(chunks: list[Chunk], intent: TemporalIntent) -> list[Chunk]:
    # Unknown/conflicting evidence remains available; this is not an ACL/filter.
    order = {"match": 0, "unknown": 1, "conflict": 1, "different_origin": 1, "mismatch": 2}
    return sorted(chunks, key=lambda chunk: order[temporal_relation(chunk, intent)])
