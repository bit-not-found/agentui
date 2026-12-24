"""Canonical per-run SourceRegistry for stable, drift-free citations.

Every component (`web_search`, `fetch_url`, Research Agent, final answer prompt,
and UI renderer) references sources by the exact stable string IDs assigned here
(`"1"`, `"2"`, ...), deduplicated by normalized URL with tracking/signed query
parameters stripped.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from urllib.parse import urlparse

from core.rag.extractor import normalize_domain


def strip_url_query_params(url: str) -> str:
    """Strip tracking/signed query parameters and fragments (`url.split('?')[0]`)."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    cleaned = cleaned.split("#", 1)[0]
    cleaned = cleaned.split("?", 1)[0]
    return cleaned.strip()


def normalize_source_url(url: str) -> str:
    """Canonical deduplication key for a URL after stripping query params & trailing slash."""
    stripped = strip_url_query_params(url)
    if not stripped:
        return ""
    parsed = urlparse(stripped)
    if parsed.scheme and parsed.netloc:
        scheme = parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = parsed.path.rstrip("/")
        return f"{scheme}://{netloc}{path}"
    return stripped.rstrip("/").lower()


@dataclass
class SourceRecord:
    """Canonical source entry held in `SourceRegistry`."""

    id: str
    url: str
    normalized_url: str
    domain: str
    title: str
    snippet: str = ""
    passages: list[str] = field(default_factory=list)
    published_at: str | None = None

    @property
    def int_id(self) -> int:
        return int(self.id)

    def best_evidence_text(self) -> str:
        """Return the richest deduplicated raw passage/snippet text for this source."""
        if self.passages:
            return "\n\n".join(self.passages)
        return self.snippet


class SourceRegistry:
    """Dict-backed canonical source registry keyed by stable string IDs (`"1"`, `"2"`, ...)."""

    def __init__(self) -> None:
        self._sources: dict[str, SourceRecord] = {}
        self._url_to_id: dict[str, str] = {}

    @property
    def sources(self) -> dict[str, SourceRecord]:
        """Read-only view of the underlying `id -> SourceRecord` dict."""
        return dict(self._sources)

    def __len__(self) -> int:
        return len(self._sources)

    def __bool__(self) -> bool:
        return bool(self._sources)

    def __contains__(self, source_id: object) -> bool:
        return str(source_id) in self._sources

    def __getitem__(self, source_id: str | int) -> SourceRecord:
        return self._sources[str(source_id)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._sources)

    def get(self, source_id: str | int) -> SourceRecord | None:
        return self._sources.get(str(source_id).strip())

    def get_by_url(self, url: str) -> SourceRecord | None:
        key = normalize_source_url(url)
        if not key:
            return None
        sid = self._url_to_id.get(key)
        return self._sources.get(sid) if sid is not None else None

    def register(
        self,
        url: str,
        *,
        title: str = "",
        snippet: str = "",
        passage: str = "",
        published_at: str | None = None,
    ) -> SourceRecord:
        """Register or merge a source by normalized URL and return its stable canonical record."""
        clean_url = strip_url_query_params(url)
        norm_key = normalize_source_url(clean_url)
        domain = normalize_domain(clean_url) or clean_url
        clean_title = " ".join((title or "").split()).strip()
        clean_snippet = " ".join((snippet or "").split()).strip()
        clean_passage = (passage or "").strip()

        existing_id = self._url_to_id.get(norm_key) if norm_key else None
        if existing_id is not None:
            rec = self._sources[existing_id]
            if clean_title and (not rec.title or rec.title == rec.url or rec.title == rec.domain):
                rec.title = clean_title
            if clean_snippet and len(clean_snippet) > len(rec.snippet):
                rec.snippet = clean_snippet
            if published_at and not rec.published_at:
                rec.published_at = published_at
            if clean_passage:
                fp = clean_passage[:160].lower()
                if all(p[:160].lower() != fp for p in rec.passages):
                    rec.passages.append(clean_passage)
                    if len(rec.passages) > 5:
                        rec.passages = rec.passages[:5]
            return rec

        next_id = str(len(self._sources) + 1)
        passages: list[str] = []
        if clean_passage:
            passages.append(clean_passage)
        elif clean_snippet:
            passages.append(clean_snippet)

        rec = SourceRecord(
            id=next_id,
            url=clean_url,
            normalized_url=norm_key,
            domain=domain,
            title=clean_title or domain or clean_url,
            snippet=clean_snippet or clean_passage[:240],
            passages=passages,
            published_at=published_at,
        )
        self._sources[next_id] = rec
        if norm_key:
            self._url_to_id[norm_key] = next_id
        return rec

    def all_records(self) -> list[SourceRecord]:
        return list(self._sources.values())

    def valid_ids(self) -> set[str]:
        return set(self._sources.keys())

    def lookup_many(
        self, source_ids: Sequence[str | int] | Iterable[str | int]
    ) -> list[SourceRecord]:
        """Resolve a sequence of canonical IDs into deduplicated SourceRecords in order."""
        out: list[SourceRecord] = []
        seen: set[str] = set()
        for raw_id in source_ids:
            sid = str(raw_id).strip().strip("[]")
            if not sid or sid in seen:
                continue
            rec = self._sources.get(sid)
            if rec is not None:
                seen.add(sid)
                out.append(rec)
        return out
