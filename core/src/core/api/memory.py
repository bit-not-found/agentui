"""REST API for Latent Semantic Memory and the Offline Markdown Web Archive."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

import yaml
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from core.memory.store import MemoryDocument, MemoryHit, MemoryKind, MemoryStore
from core.rag.crawler import WebCrawler

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/memory", tags=["memory"])

_FRONTMATTER_RE = re.compile(r"^---\s*\n([\s\S]*?)\n---\s*\n?", re.MULTILINE)
_MD_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+)$", re.MULTILINE)
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]\n]{1,140})\]\((https?://[^\s)]+)\)")
_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_TOPIC_STOPWORDS = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "have",
        "will",
        "your",
        "about",
        "into",
        "more",
        "what",
        "when",
        "where",
        "which",
        "their",
        "there",
        "these",
        "those",
        "http",
        "https",
        "html",
        "page",
        "article",
        "news",
        "guide",
        "list",
        "best",
        "review",
        "reviews",
    }
)


class MemoryDocumentResponse(BaseModel):
    id: str
    kind: MemoryKind
    title: str
    source_ref: str
    markdown_path: str | None = None
    conversation_id: str | None = None
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    importance: float
    access_count: int
    created_at: int
    updated_at: int
    last_accessed_at: int


class MemoryHitResponse(BaseModel):
    chunk_id: str
    document_id: str
    kind: MemoryKind
    title: str
    heading: str
    source_ref: str
    markdown_path: str | None = None
    content: str
    score: float
    latent_sim: float
    updated_at: int


class ActivatedSlotResponse(BaseModel):
    slot_name: str
    label: str
    chunk_id: str
    document_id: str
    kind: str
    title: str
    heading: str
    source_ref: str
    markdown_path: str | None = None
    content: str
    score: float
    latent_sim: float
    attention_weight: float
    contributing_docs: int
    updated_at: int


class MemorillaReadoutResponse(BaseModel):
    query: str
    slots: list[ActivatedSlotResponse]
    formatted_block: str
    estimated_tokens: int
    max_tokens: int
    collection_docs_scanned: int
    collection_chunks_scanned: int
    slot_count_total: int


class CreateMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20_000)
    kind: Literal["fact", "note"] = "fact"
    key: str | None = Field(default=None, max_length=120)
    importance: float = Field(default=1.4, ge=0.5, le=2.0)


class RefreshPageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=4, max_length=2048)


class UpdateArchivedPageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    markdown: str = Field(min_length=1, max_length=500_000)
    title: str | None = Field(default=None, max_length=240)


class CreateVaultNoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=240)
    markdown: str = Field(min_length=1, max_length=500_000)
    folder: str = Field(default="notes", min_length=1, max_length=64)


class PageLinkItem(BaseModel):
    label: str
    url: str


class RelatedPageSummary(BaseModel):
    id: str
    title: str
    url: str
    domain: str
    relation: str
    word_count: int = 0


class ArchivedPageDetailResponse(BaseModel):
    """Rich payload for the native in-app local Markdown reader."""

    id: str
    url: str
    domain: str
    title: str
    published_at: str | None = None
    word_count: int = 0
    reading_time_minutes: int = 1
    markdown_path: str
    frontmatter: dict[str, Any] = Field(default_factory=dict)
    markdown: str
    body_markdown: str
    outline: list[str] = Field(default_factory=list)
    outgoing_links: list[PageLinkItem] = Field(default_factory=list)
    related_pages: list[RelatedPageSummary] = Field(default_factory=list)
    updated_at: int
    from_cache: bool = True


def _get_memory_store(request: Request) -> MemoryStore:
    return request.app.state.memory_store


def _get_crawler(request: Request) -> WebCrawler:
    return request.app.state.crawler


def _split_frontmatter_and_outline(raw_md: str) -> tuple[dict[str, Any], str, list[str]]:
    frontmatter: dict[str, Any] = {}
    body = raw_md
    match = _FRONTMATTER_RE.match(raw_md)
    if match:
        try:
            parsed = yaml.safe_load(match.group(1))
            if isinstance(parsed, dict):
                frontmatter = {str(k): v for k, v in parsed.items()}
        except yaml.YAMLError:
            frontmatter = {}
        body = raw_md[match.end() :].lstrip("\n")

    outline: list[str] = []
    seen: set[str] = set()
    for m in _MD_HEADING_RE.finditer(body):
        heading = m.group(2).strip()
        if heading in ("Outline", "Key Links"):
            continue
        key = heading.lower()
        if heading and key not in seen:
            seen.add(key)
            outline.append(heading)
    return frontmatter, body, outline


def _norm_url_key(url: str) -> str:
    return url.strip().rstrip("/").lower()


def _extract_outgoing_links(
    body_md: str,
    page_url: str,
    *,
    max_links: int = 24,
) -> list[PageLinkItem]:
    self_key = _norm_url_key(page_url)
    seen: set[str] = set()
    links: list[PageLinkItem] = []
    for m in _MD_LINK_RE.finditer(body_md):
        label = re.sub(r"\s+", " ", m.group(1)).strip()
        href = m.group(2).strip().rstrip(".,;:")
        key = _norm_url_key(href)
        if not label or not href or key == self_key or key in seen:
            continue
        seen.add(key)
        links.append(PageLinkItem(label=label, url=href))
        if len(links) >= max_links:
            break
    return links


def _topic_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _TOPIC_STOPWORDS}


async def _find_related_pages(
    store: MemoryStore,
    doc: MemoryDocument,
    domain: str,
    outgoing_links: list[PageLinkItem],
    *,
    max_items: int = 8,
) -> list[RelatedPageSummary]:
    try:
        candidates = await store.list_documents(kind="web_page", limit=120)
    except Exception:
        return []

    outgoing_keys = {_norm_url_key(item.url) for item in outgoing_links}
    self_tokens = _topic_tokens(f"{doc.title} {doc.summary}")
    self_domain = domain.lower().strip()

    scored: list[tuple[int, int, RelatedPageSummary]] = []
    for cand in candidates:
        if cand.id == doc.id:
            continue
        cand_url = cand.source_ref or ""
        cand_key = _norm_url_key(cand_url)
        cand_domain = str(cand.metadata.get("domain") or "").lower().strip()
        cand_words = int(cand.metadata.get("word_count") or 0)

        relation = ""
        rank = 0
        if cand_key and cand_key in outgoing_keys:
            relation = "linked"
            rank = 300
        else:
            cand_tokens = _topic_tokens(f"{cand.title} {cand.summary}")
            overlap = len(self_tokens & cand_tokens)
            if self_domain and cand_domain == self_domain:
                relation = "same_domain"
                rank = 200 + min(overlap * 10, 50)
            elif overlap >= 2:
                relation = "related_topic"
                rank = 100 + min(overlap * 15, 80)

        if not relation:
            continue

        scored.append(
            (
                rank,
                cand.updated_at,
                RelatedPageSummary(
                    id=cand.id,
                    title=cand.title or cand_domain or cand_url,
                    url=cand_url,
                    domain=cand_domain,
                    relation=relation,
                    word_count=cand_words,
                ),
            )
        )

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:max_items]]


def _build_page_detail(
    doc: MemoryDocument,
    raw_md: str,
    *,
    from_cache: bool,
    outgoing_links: list[PageLinkItem] | None = None,
    related_pages: list[RelatedPageSummary] | None = None,
) -> ArchivedPageDetailResponse:
    frontmatter, body_md, outline = _split_frontmatter_and_outline(raw_md)
    domain = str(doc.metadata.get("domain") or frontmatter.get("domain") or "")
    published_at = doc.metadata.get("published_at") or frontmatter.get("published_at")
    word_count = int(doc.metadata.get("word_count") or frontmatter.get("word_count") or 0)
    if word_count <= 0 and body_md:
        word_count = len(body_md.split())
    reading_time = max(1, round(word_count / 220)) if word_count > 0 else 1
    links = (
        outgoing_links
        if outgoing_links is not None
        else _extract_outgoing_links(body_md, doc.source_ref)
    )
    return ArchivedPageDetailResponse(
        id=doc.id,
        url=doc.source_ref,
        domain=domain,
        title=doc.title,
        published_at=str(published_at) if published_at else None,
        word_count=word_count,
        reading_time_minutes=reading_time,
        markdown_path=doc.markdown_path or "",
        frontmatter=frontmatter,
        markdown=raw_md,
        body_markdown=body_md,
        outline=outline,
        outgoing_links=links,
        related_pages=related_pages or [],
        updated_at=doc.updated_at,
        from_cache=from_cache,
    )


async def _build_page_detail_enriched(
    store: MemoryStore,
    doc: MemoryDocument,
    raw_md: str,
    *,
    from_cache: bool,
) -> ArchivedPageDetailResponse:
    frontmatter, body_md, _ = _split_frontmatter_and_outline(raw_md)
    domain = str(doc.metadata.get("domain") or frontmatter.get("domain") or "")
    outgoing_links = _extract_outgoing_links(body_md, doc.source_ref)
    related_pages = await _find_related_pages(store, doc, domain, outgoing_links)
    return _build_page_detail(
        doc,
        raw_md,
        from_cache=from_cache,
        outgoing_links=outgoing_links,
        related_pages=related_pages,
    )


def _doc_to_response(doc: MemoryDocument) -> MemoryDocumentResponse:
    return MemoryDocumentResponse(
        id=doc.id,
        kind=doc.kind,
        title=doc.title,
        source_ref=doc.source_ref,
        markdown_path=doc.markdown_path,
        conversation_id=doc.conversation_id,
        summary=doc.summary,
        metadata=doc.metadata,
        importance=doc.importance,
        access_count=doc.access_count,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        last_accessed_at=doc.last_accessed_at,
    )


def _hit_to_response(hit: MemoryHit) -> MemoryHitResponse:
    return MemoryHitResponse(
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        kind=hit.kind,
        title=hit.title,
        heading=hit.heading,
        source_ref=hit.source_ref,
        markdown_path=hit.markdown_path,
        content=hit.content,
        score=hit.score,
        latent_sim=hit.latent_sim,
        updated_at=hit.updated_at,
    )


@router.get("/stats")
async def memory_stats(request: Request) -> dict[str, Any]:
    """Return latent memory counts, active encoder info, and offline archive path."""
    store = _get_memory_store(request)
    return await store.stats()


@router.get("", response_model=list[MemoryDocumentResponse])
async def list_memories(
    request: Request,
    kind: MemoryKind | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[MemoryDocumentResponse]:
    """List persistent memory documents (facts, episodes, notes, archived web pages)."""
    store = _get_memory_store(request)
    docs = await store.list_documents(kind=kind, limit=limit, offset=offset)
    return [_doc_to_response(d) for d in docs]


@router.get("/search", response_model=list[MemoryHitResponse])
async def search_memories(
    request: Request,
    q: str = Query(min_length=1, max_length=500),
    kind: MemoryKind | None = Query(default=None),
    top_k: int = Query(default=6, ge=1, le=20),
    max_chars: int = Query(default=2400, ge=250, le=16000),
) -> list[MemoryHitResponse]:
    """Query the Memorilla-inspired latent semantic memory + offline archive."""
    store = _get_memory_store(request)
    hits = await store.recall(
        q,
        kinds=[kind] if kind else None,
        top_k=top_k,
        max_chars=max_chars,
        min_score=0.12,
    )
    return [_hit_to_response(h) for h in hits]


@router.get("/slots", response_model=MemorillaReadoutResponse)
async def read_memorilla_slots(
    request: Request,
    q: str = Query(min_length=1, max_length=500),
    kind: MemoryKind | None = Query(default=None),
    max_tokens: int = Query(default=260, ge=80, le=2000),
    slot_count: int = Query(default=5, ge=2, le=8),
) -> MemorillaReadoutResponse:
    """Query MEMORILLA collection-wide learned memory slots within a strict fixed token budget."""
    store = _get_memory_store(request)
    readout = await store.read_memory_slots(
        q,
        kinds=[kind] if kind else None,
        max_tokens=max_tokens,
        slot_count=slot_count,
    )
    return MemorillaReadoutResponse(
        query=readout.query,
        slots=[
            ActivatedSlotResponse(
                slot_name=s.slot_name,
                label=s.label,
                chunk_id=s.chunk_id,
                document_id=s.document_id,
                kind=s.kind,
                title=s.title,
                heading=s.heading,
                source_ref=s.source_ref,
                markdown_path=s.markdown_path,
                content=s.content,
                score=s.score,
                latent_sim=s.latent_sim,
                attention_weight=s.attention_weight,
                contributing_docs=s.contributing_docs,
                updated_at=s.updated_at,
            )
            for s in readout.slots
        ],
        formatted_block=readout.formatted_block,
        estimated_tokens=readout.estimated_tokens,
        max_tokens=readout.max_tokens,
        collection_docs_scanned=readout.collection_docs_scanned,
        collection_chunks_scanned=readout.collection_chunks_scanned,
        slot_count_total=readout.slot_count_total,
    )


@router.post("", response_model=MemoryDocumentResponse, status_code=status.HTTP_201_CREATED)
async def create_memory(
    request: Request,
    body: CreateMemoryRequest,
) -> MemoryDocumentResponse:
    """Save a durable fact or note into latent semantic memory."""
    store = _get_memory_store(request)
    if body.kind == "fact":
        doc = await store.save_fact(
            title=body.title,
            content=body.content,
            key=body.key,
            importance=body.importance,
        )
    else:
        doc = await store.upsert_document(
            kind="note",
            title=body.title.strip(),
            content=body.content.strip(),
            source_ref=body.key or "",
            importance=body.importance,
        )
    logger.info("Saved memory doc_id=%s kind=%s", doc.id, doc.kind)
    return _doc_to_response(doc)


@router.get("/pages", response_model=list[MemoryDocumentResponse])
async def list_archived_pages(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[MemoryDocumentResponse]:
    """List all visited websites archived as offline Markdown."""
    store = _get_memory_store(request)
    docs = await store.list_documents(kind="web_page", limit=limit, offset=offset)
    return [_doc_to_response(d) for d in docs]


@router.get("/pages/by-url", response_model=ArchivedPageDetailResponse)
async def get_or_archive_page_by_url(
    request: Request,
    url: str = Query(min_length=4, max_length=2048),
    fetch_if_missing: bool = Query(default=True),
) -> ArchivedPageDetailResponse:
    """Return local offline Markdown for a URL (fetching & archiving on demand if missing)."""
    store = _get_memory_store(request)
    cleaned_url = url.strip()
    if not cleaned_url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only http:// and https:// URLs are supported.",
        )

    existing = await store.get_offline_web_page(cleaned_url)
    if existing is not None:
        doc, md_text = existing
        return await _build_page_detail_enriched(store, doc, md_text, from_cache=True)

    if not fetch_if_missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Page is not in the local offline Markdown archive.",
        )

    crawler = _get_crawler(request)
    outcomes = await crawler.crawl_urls_detailed([cleaned_url])
    primary = outcomes[0] if outcomes else None
    if primary is None or not primary.ok or primary.page is None:
        reason = primary.error_reason if primary and primary.error_reason else "fetch_failed"
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not archive page locally ({reason}).",
        )

    doc, archived = await store.archive_web_page(primary.page)
    return await _build_page_detail_enriched(store, doc, archived.markdown_text, from_cache=False)


@router.post("/pages/refresh", response_model=ArchivedPageDetailResponse)
async def refresh_archived_page(
    request: Request,
    body: RefreshPageRequest,
) -> ArchivedPageDetailResponse:
    """Re-fetch a webpage live and update its local Markdown archive and latent vectors."""
    store = _get_memory_store(request)
    cleaned_url = body.url.strip()
    if not cleaned_url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only http:// and https:// URLs are supported.",
        )

    crawler = _get_crawler(request)
    outcomes = await crawler.crawl_urls_detailed([cleaned_url])
    primary = outcomes[0] if outcomes else None
    if primary is None or not primary.ok or primary.page is None:
        reason = primary.error_reason if primary and primary.error_reason else "fetch_failed"
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not refresh page live ({reason}).",
        )

    doc, archived = await store.archive_web_page(primary.page)
    return await _build_page_detail_enriched(store, doc, archived.markdown_text, from_cache=False)


@router.post(
    "/pages/note",
    response_model=ArchivedPageDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_vault_note(
    request: Request,
    body: CreateVaultNoteRequest,
) -> ArchivedPageDetailResponse:
    """Create a new user-authored Markdown note directly in the offline Vault archive."""
    store = _get_memory_store(request)
    doc, md_text = await store.create_vault_note(
        title=body.title,
        markdown_text=body.markdown,
        folder=body.folder,
    )
    return await _build_page_detail_enriched(store, doc, md_text, from_cache=True)


@router.put("/pages/{doc_id}", response_model=ArchivedPageDetailResponse)
async def update_archived_page(
    request: Request,
    doc_id: str,
    body: UpdateArchivedPageRequest,
) -> ArchivedPageDetailResponse:
    """Save user edits directly to an archived Markdown page or Vault note and re-index memory."""
    store = _get_memory_store(request)
    updated = await store.update_archived_markdown(
        doc_id,
        markdown_text=body.markdown,
        title=body.title,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Archived Markdown page '{doc_id}' not found",
        )
    doc, md_text = updated
    return await _build_page_detail_enriched(store, doc, md_text, from_cache=True)


@router.get("/pages/{doc_id}", response_model=ArchivedPageDetailResponse)
async def get_archived_page_detail(
    request: Request,
    doc_id: str,
) -> ArchivedPageDetailResponse:
    """Return structured offline Markdown reader detail by document ID."""
    store = _get_memory_store(request)
    doc = await store.get_document(doc_id)
    if doc is None or not doc.markdown_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Archived Markdown page '{doc_id}' not found",
        )
    md_text = await store.archive.read_markdown(doc.markdown_path)
    if md_text is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Archived Markdown file missing on disk for '{doc_id}'",
        )
    return await _build_page_detail_enriched(store, doc, md_text, from_cache=True)


@router.get("/pages/{doc_id}/markdown", response_class=PlainTextResponse)
async def get_archived_page_markdown(request: Request, doc_id: str) -> PlainTextResponse:
    """Return the full offline Markdown document for an archived webpage."""
    store = _get_memory_store(request)
    doc = await store.get_document(doc_id)
    if doc is None or not doc.markdown_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Archived Markdown page '{doc_id}' not found",
        )
    md_text = await store.archive.read_markdown(doc.markdown_path)
    if md_text is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Archived Markdown file missing on disk for '{doc_id}'",
        )
    return PlainTextResponse(content=md_text, media_type="text/markdown; charset=utf-8")


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    request: Request,
    doc_id: str,
    delete_file: bool = Query(default=True),
) -> None:
    """Forget/delete a memory document (and optionally remove its offline .md file)."""
    store = _get_memory_store(request)
    deleted = await store.delete_document(doc_id, delete_file=delete_file)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory document '{doc_id}' not found",
        )
    logger.info("Deleted memory doc_id=%s", doc_id)
