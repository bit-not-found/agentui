"""Isolated Per-Member MEMORILLA Latent Memory & Private Markdown Archive for the LLM Council.

Each Council Member maintains its OWN dedicated SQLite WAL/FTS5 database, its OWN
MEMORILLA float32 latent semantic memory slots, its OWN Web-RAG chunk index, and its OWN
private Markdown web archive under `<council_memory_dir>/<member_slug>/`.

Guarantees:
- Council web searches & crawled articles are NEVER written into the user's normal archive
  (`data/knowledge/pages/` or `data/agent_core.db`).
- Each Council Member can fully read through its own archived Markdown sources, recall
  past research via MEMORILLA, verify recency via live web search, and accumulate domain
  knowledge across council sessions independently from the other council members.
- Incognito council runs use an ephemeral temporary directory purged immediately on close.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.memory.encoder import HybridLatentEncoder
from core.memory.store import MemoryStore
from core.rag.extractor import ExtractedPage
from core.rag.retriever import WebRagStore
from core.store.db import Database

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def member_memory_slug(member_key: str) -> str:
    """Turn a model/seat key into a safe, deterministic directory slug."""
    cleaned = _SLUG_RE.sub("_", member_key.strip().lower()).strip("_")
    return (cleaned[:64] or "council_member").strip("_")


@dataclass
class CouncilMemberMemory:
    """Isolated MEMORILLA + Web-RAG + private Markdown archive bundle for one Council Member."""

    slug: str
    root_dir: Path
    db: Database
    memory_store: MemoryStore
    rag_store: WebRagStore
    ephemeral: bool = False

    async def archive_page(self, page: ExtractedPage, *, ttl_seconds: int = 86_400) -> str | None:
        """Store a crawled page ONLY inside this member's private Web-RAG + Markdown archive."""
        await self.rag_store.index_page(page, ttl_seconds=ttl_seconds)
        if page.looks_like_js_shell or page.blocked_reason or page.word_count < 20:
            return None
        try:
            _doc, archived = await self.memory_store.archive_web_page(page)
            return str(archived.markdown_path)
        except Exception as exc:
            logger.warning(
                "Council member %s archive write skipped (%s)", self.slug, type(exc).__name__
            )
            return None

    async def read_full_archived_source(
        self,
        query_or_url: str,
        *,
        max_chars: int = 12_000,
    ) -> dict[str, Any] | None:
        """Fully read through an archived Markdown source from THIS member's private archive.

        Returns metadata + complete untruncated Markdown content (capped at `max_chars` only
        for extreme pages) so the member can verify claims & cite exact Harvard metadata.
        """
        raw = query_or_url.strip()
        if not raw:
            return None

        doc = None
        full_text = ""
        if raw.startswith(("http://", "https://")):
            found = await self.memory_store.get_offline_web_page(raw)
            if found is not None:
                doc, full_text = found
        if doc is None:
            hits = await self.memory_store.recall(
                raw,
                kinds=["web_page", "note"],
                top_k=3,
                max_chars=2400,
                min_score=0.14,
            )
            if hits:
                doc = await self.memory_store.get_document(hits[0].document_id)

        if doc is None:
            return None

        if not full_text and doc.markdown_path:
            md_file = Path(doc.markdown_path)
            if not md_file.is_absolute():
                md_file = self.root_dir / "archive" / md_file
            if md_file.exists() and md_file.is_file():
                try:
                    full_text = md_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    full_text = ""

        if not full_text:
            # Reconstruct from stored chunks in this member's SQLite DB
            cursor = await self.db.conn.execute(
                """
                SELECT heading, content FROM memory_chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc.id,),
            )
            rows = await cursor.fetchall()
            parts: list[str] = []
            for r in rows:
                h = str(r["heading"] or "").strip()
                c = str(r["content"] or "").strip()
                if h:
                    parts.append(f"## {h}\n{c}")
                elif c:
                    parts.append(c)
            full_text = "\n\n".join(parts).strip()

        if len(full_text) > max_chars:
            full_text = (
                full_text[:max_chars].rstrip() + "\n\n[... truncated for context window ...]"
            )

        return {
            "document_id": doc.id,
            "kind": doc.kind,
            "title": doc.title,
            "source_ref": doc.source_ref,
            "markdown_path": doc.markdown_path,
            "metadata": doc.metadata,
            "updated_at": doc.updated_at,
            "content": full_text,
        }

    async def save_member_report(
        self,
        *,
        topic: str,
        report_text: str,
        model_name: str,
        source_urls: list[str],
    ) -> None:
        """Persist this member's finished academic report into its own private MEMORILLA store."""
        if not report_text.strip():
            return
        try:
            await self.memory_store.upsert_document(
                kind="note",
                title=f"Council Report ({model_name}): {topic[:120]}",
                content=report_text[:10_000],
                source_ref=f"council://{self.slug}/{member_memory_slug(topic[:60])}",
                importance=1.25,
                metadata={
                    "model": model_name,
                    "topic": topic[:200],
                    "source_urls": source_urls[:20],
                },
            )
        except Exception as exc:
            logger.warning(
                "Council member %s report persistence skipped (%s)", self.slug, type(exc).__name__
            )

    async def close(self) -> None:
        await self.db.close()
        if self.ephemeral and self.root_dir.exists():
            shutil.rmtree(self.root_dir, ignore_errors=True)


class CouncilMemberMemoryPool:
    """Manages isolated per-member MEMORILLA stores across council sessions."""

    def __init__(
        self,
        base_dir: Path,
        *,
        encoder: HybridLatentEncoder | None = None,
    ) -> None:
        self._base_dir = base_dir
        self._encoder = encoder or HybridLatentEncoder()
        self._members: dict[str, CouncilMemberMemory] = {}
        self._lock = asyncio.Lock()

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    async def get_member_memory(
        self,
        member_key: str,
        *,
        incognito: bool = False,
    ) -> CouncilMemberMemory:
        """Return (and lazily initialize) the isolated MEMORILLA store for a council member."""
        slug = member_memory_slug(member_key)
        if incognito:
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"council_inc_{slug}_"))
            db = Database(tmp_dir / "memorilla.db")
            await db.open()
            return CouncilMemberMemory(
                slug=slug,
                root_dir=tmp_dir,
                db=db,
                memory_store=MemoryStore(
                    db,
                    knowledge_dir=tmp_dir / "archive",
                    encoder=self._encoder,
                ),
                rag_store=WebRagStore(db),
                ephemeral=True,
            )

        async with self._lock:
            existing = self._members.get(slug)
            if existing is not None:
                return existing
            member_dir = self._base_dir / slug
            member_dir.mkdir(parents=True, exist_ok=True)
            db = Database(member_dir / "memorilla.db")
            await db.open()
            bundle = CouncilMemberMemory(
                slug=slug,
                root_dir=member_dir,
                db=db,
                memory_store=MemoryStore(
                    db,
                    knowledge_dir=member_dir / "archive",
                    encoder=self._encoder,
                ),
                rag_store=WebRagStore(db),
                ephemeral=False,
            )
            self._members[slug] = bundle
            logger.info("Initialized isolated Council MEMORILLA store slug=%s", slug)
            return bundle

    async def close_all(self) -> None:
        """Cleanly close all open council member SQLite databases."""
        async with self._lock:
            bundles = list(self._members.values())
            self._members.clear()
        for bundle in bundles:
            with contextlib.suppress(Exception):
                await bundle.close()
