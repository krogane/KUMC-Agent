"""Retain document references without fetching URLs or expiring CDN signatures."""
from __future__ import annotations

import re
from kumc_agent.infra.loaders.html_references import allowed_reference_url


def message_reference_metadata(message) -> dict[str, object]:
    urls = re.findall(r"https?://[^\s<>]+", str(getattr(message, "content", "") or ""))
    urls.extend(str(getattr(embed, "url", "") or "") for embed in getattr(message, "embeds", []) or [])
    links = list(dict.fromkeys(url for raw in urls
                              if (url := allowed_reference_url(raw.rstrip(').,。）」』]')))))[:20]
    attachments = []
    for item in (getattr(message, "attachments", []) or [])[:20]:
        attachments.append({
            "id": str(item.id), "filename": str(item.filename)[:512],
            "content_type": str(getattr(item, "content_type", "") or ""),
            "size": max(0, int(getattr(item, "size", 0) or 0)),
            "extraction_status": "attachment_not_extracted",
        })
    return {"document_reference_links": links, "attachments": attachments, "reference_collection_version": 1}


def append_reference_text(text: str, metadata: dict[str, object]) -> str:
    lines = [text] if text else []
    for link in metadata.get("document_reference_links", []):
        lines.append(f"資料参照（リンク先本文未確認）: {link}")
    for item in metadata.get("attachments", []):
        lines.append(f"添付ファイル（本文未抽出）: {item['filename']} ({item['content_type']})")
    return "\n".join(lines)
