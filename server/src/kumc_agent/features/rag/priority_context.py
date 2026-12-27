"""Deterministic reference/date candidates from the pinned, access-checked index.

These candidates need no model call. A date match is a retrieval hint, never a
claim that an event happened or that an announcement's weekday is correct.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
import re
import unicodedata
from urllib.parse import parse_qs, urlsplit

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.infra.indexing.sparse_normalizer import SparseNormalizer, SparseNormalizerConfig
from kumc_agent.features.rag.temporal import enrich_temporal_metadata
from kumc_agent.utils.reference_time import reference_now
from kumc_agent.utils.search_trace import text_hash

_URL = re.compile(r"https?://[^\s<>\"'）)\]、。]+")
_FILE_ID = re.compile(r"[A-Za-z0-9_-]{5,100}")
_FOLLOWUP = re.compile(r"^(?:これ|それ|この(?:資料|ファイル|リンク|PDF)|その(?:資料|ファイル|リンク|PDF)|さっきの|先ほどの)", re.I)
_RELATIVE = re.compile(r"今日|本日|明日|昨日|今週|来週|先週")
_QUESTION_WORDS = frozenset({"今日", "本日", "明日", "昨日", "今週", "来週", "先週", "何", "なん", "何だ", "何や", "やる", "ある", "する", "いる", "なる", "はず", "予定", "開催", "教える", "知る", "確認", "情報", "内容", "どう", "どんな", "いつ", "お願い", "これ", "それ", "です", "ます"})
_MONTH_DAY = re.compile(r"(?<!\d)(?:(20\d{2})[年/.-])?(\d{1,2})[/月](\d{1,2})(?:日)?(?!\d)")
_LINK_REQUEST = re.compile(r"リンク|url|所在|どこに|探して", re.I)
_LINK_NOISE = _QUESTION_WORDS | {"過去", "以前", "最新", "一覧", "リンク", "url", "資料", "ファイル", "保存", "場所", "探す", "出す", "欲しい", "ください", "下さい", "スプレッドシート", "pdf"}


def drive_file_ids(text: str) -> tuple[str, ...]:
    ids = []
    for match in _URL.finditer(text):
        try:
            url = urlsplit(match.group())
            if (url.scheme != "https" or url.hostname not in {"drive.google.com", "docs.google.com"}
                    or url.username or url.password or url.port not in {None, 443}):
                continue
        except ValueError:
            continue
        path = re.fullmatch(r"/(?:file|document|spreadsheets|presentation)/d/([A-Za-z0-9_-]+)(?:/[^?]*)?", url.path)
        value = path.group(1) if path else (parse_qs(url.query).get("id", [""])[0] if url.path == "/open" else "")
        if _FILE_ID.fullmatch(value) and value not in ids:
            ids.append(value)
    return tuple(ids)


def referenced_file_ids(query: str, history=(), *, use_history: bool = False) -> tuple[str, ...]:
    explicit = drive_file_ids(query)
    if explicit or _URL.search(query) or not use_history or not _FOLLOWUP.search(query.strip()):
        return explicit
    # Only user-written URLs can resolve a deictic reference. Stop at a topic
    # change; never promote an assistant's suggested/invented link into evidence.
    for turn in reversed(history or ()):
        user = turn.get("user", "") if isinstance(turn, dict) else turn[0] if isinstance(turn, (list, tuple)) and turn else ""
        if not isinstance(user, str):
            break
        ids = drive_file_ids(user)
        if ids:
            return ids
        if not _FOLLOWUP.search(user.strip()):
            break
    return ()


def requests_named_file(query: str) -> bool:
    return bool(_LINK_REQUEST.search(query)) and not bool(_URL.search(query))


def named_file_candidates(chunks, *, query: str, limit: int) -> list[Chunk]:
    """Require every meaningful query term in metadata and one in the filename.

    This complements body retrieval for titles such as an unnamed PDF in a
    newsletter folder. It does not infer the document's contents from its name.
    """
    if not requests_named_file(query):
        return []
    normalizer = SparseNormalizer(config=SparseNormalizerConfig(remove_stopwords=True))
    terms = {token.casefold() for token in normalizer.normalize_tokens(query)
             if len(token) >= 2 and token.casefold() not in _LINK_NOISE}
    if len(terms) < 2:
        return []
    found = {}
    past_only = bool(re.search(r"過去|以前|歴代", query))
    for chunk in chunks:
        meta = chunk.metadata
        file_id = meta.get("drive_file_id")
        title = unicodedata.normalize("NFKC", str(meta.get("drive_file_name") or "")).casefold()
        path = unicodedata.normalize("NFKC", str(meta.get("drive_file_path") or "")).casefold()
        if past_only:
            year = enrich_temporal_metadata(chunk).metadata.get("event_year")
            archived = bool(re.search(r"(?:^|/)(?:アーカイブ|archives?)(?:/|$)", path))
            if not archived and not (isinstance(year, int) and year < reference_now().year):
                continue
        if (not file_id or not any(term in title for term in terms)
                or not all(term in title + " " + path for term in terms)):
            continue
        if file_id not in found or chunk.index < found[file_id].index:
            found[file_id] = chunk
    def relevance(chunk):
        title = unicodedata.normalize("NFKC", str(chunk.metadata.get("drive_file_name") or "")).casefold()
        title = re.sub(r"\.[a-z0-9]{2,5}$", "", title)
        title = re.sub(r"^[\s\d_\-]+", "", title).strip()
        # An exact title beats a recently updated derivative, back cover, or
        # working asset. Modification time is only a tie-breaker for discovery.
        return (title in terms, -len(title), str(chunk.metadata.get("drive_modified_time") or ""))
    matches = sorted(found.values(), key=relevance, reverse=True)
    return [replace(chunk, metadata={**chunk.metadata, "query_name_path_match": "all_query_terms",
                    "skip_parent_context": True}) for chunk in matches[:limit]]


@dataclass(frozen=True)
class QueryDateWindow:
    start: date
    end: date

    def description(self) -> str:
        return (f"質問の対象期間（日本時間）: {self.start.isoformat()}～{self.end.isoformat()}。"
                "投稿日時と開催日は別です。期間内の開催を本文で確認できない記録を今回の予定と断定しないでください。")


def _relative_window(word: str, anchor: date) -> QueryDateWindow:
    if "週" in word:
        start = anchor - timedelta(days=anchor.weekday()) + timedelta(days={"先週": -7, "今週": 0, "来週": 7}[word])
        return QueryDateWindow(start, start + timedelta(days=6))
    day = anchor + timedelta(days={"昨日": -1, "今日": 0, "本日": 0, "明日": 1}[word])
    return QueryDateWindow(day, day)


def resolve_date_window(query: str) -> QueryDateWindow | None:
    words = set(_RELATIVE.findall(unicodedata.normalize("NFKC", query)))
    # Multiple different periods require comparison, not a guessed single date.
    windows = {_relative_window(word, reference_now().date()) for word in words}
    return next(iter(windows)) if len(windows) == 1 else None


def _parse_date(value: object) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10].replace("/", "-"))
    except ValueError:
        return None


def _event_relation(text: str, posted: date, window: QueryDateWindow) -> str:
    dates = []
    for year, month, day in _MONTH_DAY.findall(unicodedata.normalize("NFKC", text)):
        try:
            if year:
                dates.append(date(int(year), int(month), int(day)))
            else:
                candidates = [date(y, int(month), int(day)) for y in (posted.year-1, posted.year, posted.year+1)]
                dates.append(min(candidates, key=lambda d: abs((d-posted).days)))
        except ValueError:
            continue
    if dates:
        return "date_mentioned_in_window" if any(window.start <= d <= window.end for d in dates) else "outside_window"
    for word in _RELATIVE.findall(text):
        period = _relative_window(word, posted)
        if window.start <= period.start and period.end <= window.end:
            return "relative_date_in_window"
    return "event_date_unconfirmed"


def recent_message_candidates(chunks, *, query: str, window: QueryDateWindow,
                              lookback_days: int, limit: int) -> list[Chunk]:
    normalizer = SparseNormalizer(config=SparseNormalizerConfig(remove_stopwords=True))
    tokens = {t.casefold() for t in normalizer.normalize_tokens(query)
              if len(t) >= 2 and t not in _QUESTION_WORDS and not t.isdigit()}
    if not tokens or limit <= 0:
        return []
    earliest = window.start - timedelta(days=lookback_days)
    today = reference_now().date()
    candidates = {}
    for chunk in chunks:
        meta = chunk.metadata
        if meta.get("source_type") not in {"messages", "discord_message"}:
            continue
        last = _parse_date(meta.get("last_message_date"))
        if last and last < earliest:
            continue
        for span in meta.get("message_spans") or ():
            if not isinstance(span, dict) or not span.get("message_id"):
                continue
            posted = _parse_date(span.get("date"))
            if posted is None or not earliest <= posted <= today:
                continue
            start, end = span.get("start"), span.get("end")
            if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(chunk.text):
                continue
            body = chunk.text[start:end].strip()
            overlap = sum(token in body.casefold() for token in tokens)
            if not overlap:
                continue
            relation = _event_relation(body, posted, window)
            if relation == "outside_window":
                continue
            message_id = str(span["message_id"])
            # Preserve exact message provenance when removing neighbouring dates.
            header = posted.strftime("%Y/%m/%d") + "\n"
            text = header + body
            metadata = {**meta, "chunk_stage": "query_recent_message", "chunk_id": message_id,
                "skip_parent_context": True, "first_message_date": posted.isoformat(),
                "last_message_date": posted.isoformat(), "message_ids": [message_id],
                "first_message_id": message_id, "last_message_id": message_id, "message_id": message_id,
                "message_date_scope": "source_span",
                "message_spans": [{"start": len(header), "end": len(text), "message_id": message_id,
                                   "date": posted.strftime("%Y/%m/%d")}],
                "query_date_window": f"{window.start.isoformat()}..{window.end.isoformat()}",
                "query_event_date_relation": relation}
            candidate = replace(chunk, id=text_hash(chunk.id + message_id), text=text, metadata=metadata)
            key = (str(meta.get("guild_id")), str(meta.get("channel_id")), message_id)
            score = (relation != "event_date_unconfirmed", overlap, posted.toordinal())
            if key not in candidates or score > candidates[key][0]:
                candidates[key] = (score, candidate)
    return [item[1] for item in sorted(candidates.values(), key=lambda item: item[0], reverse=True)[:limit]]
