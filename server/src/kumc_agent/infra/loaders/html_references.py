"""Read known document links from HTML without executing or following them."""
from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urlsplit


def allowed_reference_url(href: str) -> str | None:
    if not href or len(href) > 2048 or any(ord(c) < 33 for c in href):
        return None
    try:
        parsed = urlsplit(href)
        if (parsed.scheme != "https" or parsed.username or parsed.password
                or parsed.port not in (None, 443)):
            return None
    except ValueError:
        return None
    if parsed.hostname not in {"canva.com", "www.canva.com", "docs.google.com", "drive.google.com"}:
        return None
    return href


class _ReferenceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href") or ""
        if allowed_reference_url(href) is None:
            return
        if href not in self.links and len(self.links) < 20:
            self.links.append(href)


def extract_reference_links(content: bytes) -> list[str]:
    parser = _ReferenceParser()
    parser.feed(content.decode("utf-8-sig", errors="replace"))
    return parser.links
