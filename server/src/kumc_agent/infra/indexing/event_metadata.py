"""Conservative event-year hints; modification time is never an event date."""
from __future__ import annotations

import re
import unicodedata


def infer_event_metadata(*, name: str, path: str) -> dict[str, object]:
    name, path = (unicodedata.normalize("NFKC", value).casefold() for value in (name, path))
    text = name + "/" + path
    if re.search(r"(?<![a-z])nf(?![a-z])|11月祭", text):
        event_type = "nf"
    elif "サークル大百科" in text:
        event_type = "encyclopedia"
    elif "新歓" in text:
        event_type = "welcome"
    else:
        return {"event_year_status": "unknown"}
    evidence = []
    for label, value in (("name", name), ("path", path)):
        years = {int(y) for y in re.findall(r"(?<!\d)(20\d{2})(?!\d)", value)}
        years.update(2000 + int(y) for y in re.findall(r"(?<!\d)(\d{2})\s*nf", value))
        years.update(2000 + int(y) for y in re.findall(r"(?<!\d)(\d{2})\s*新歓", value))
        evidence.extend({"field": label, "year": year} for year in sorted(years))
    years = sorted({row["year"] for row in evidence})
    result: dict[str, object] = {
        "event_type": event_type, "event_year_candidates": years,
        "event_year_provenance": evidence,
        "event_year_status": "conflict" if len(years) > 1 else "inferred" if years else "unknown",
    }
    if len(years) == 1:
        if event_type == "nf":
            result["event_year"] = years[0]
        elif "新歓" in text or re.search(r"20\d{2}年?春", text):
            result["publication_year"] = years[0]
        # An archive folder year alone does not establish a publication edition.
    return result
