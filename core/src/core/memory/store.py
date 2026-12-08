"""Memorilla-inspired Persistent Latent Semantic Memory Store & Offline Web Archive.

Architecture (inspired by Stanford SNAP's Memorilla — Latent Semantic Memory for LLMs):
1. Encode-Once Persistent Write Path:
   - Websites, user facts, notes, and conversation episodes are chunked and encoded ONCE
     into L2-normalized float32 latent vectors stored in SQLite WAL + FTS5.
   - Visited websites are simultaneously archived as clean, human-readable Markdown files
     under `<knowledge_dir>/pages/` for permanent 100% offline access.
2. Query-Dependent Compressed Read Path (`recall`):
   - Encodes the live query into the same latent vector space.
   - Combines latent cosine similarity + FTS5 BM25 + recency + importance + MMR diversity
     deduplication to select only the highest-signal memory chunks.
   - Compresses them into a tiny, fixed-size memory block tailored to CPU prefill speed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from core.memory.encoder import (
    EncodedVector,
    HybridLatentEncoder,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from core.memory.extractor import build_episode_digest, extract_user_facts
from core.memory.markdown_archive import ArchivedMarkdownPage, MarkdownArchive
from core.rag.chunker import chunk_page
from core.rag.extractor import ExtractedPage
from core.rag.retriever import extract_query_terms, is_list_query
from core.schemas import CitationPart
from core.store.db import Database

logger = logging.getLogger(__name__)

MemoryKind = Literal["fact", "episode", "web_page", "note"]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_MEMORY_OVERVIEW_RE = re.compile(
    r"\b("
    r"(?:is\s+your|do\s+you\s+have|check\s+your)\s+(?:chat\s+)?(?:history|histroy|memory)"
    r"|(?:history|histroy|memory)\s+(?:turned\s+on|enabled|working|active|on)"
    r"|what\s+(?:chats?|conversations?|topics?)\s+(?:we(?:'ve|\s+have)?|have\s+we)\s+had"
    r"|(?:our|my)\s+(?:past|previous|recent|saved|earlier)\s+(?:chats?|conversations?)"
    r"|do\s+you\s+(?:know|remember)\s+(?:what\s+chats?|our\s+chats?|my\s+chats?|me|about\s+me)"
    r"|what\s+do\s+you\s+(?:remember|know)\s+(?:about\s+me|from\s+(?:earlier|before|past\s+chats?))"
    r"|(?:show|list|summarize)\s+(?:my\s+)?(?:chat\s+history|past\s+chats?|memories|saved\s+pages|archived\s+pages|offline\s+archive)"
    r"|what(?:'s|\s+is)\s+in\s+(?:your|my)\s+(?:memory|archive|history)"
    r")\b",
    re.IGNORECASE,
)


def is_memory_overview_query(text: str) -> bool:
    """Detect meta-questions about chat history, remembered facts, or offline archives."""
    return bool(_MEMORY_OVERVIEW_RE.search(text.strip()))


@dataclass(frozen=True)
class MemoryDocument:
    """Persistent document stored in the latent semantic memory database."""

    id: str
    kind: MemoryKind
    title: str
    source_ref: str
    markdown_path: str | None
    conversation_id: str | None
    summary: str
    metadata: dict[str, Any]
    importance: float
    access_count: int
    created_at: int
    updated_at: int
    last_accessed_at: int


@dataclass(frozen=True)
class MemoryHit:
    """Single query-dependent memory hit selected by hybrid latent + BM25 recall."""

    chunk_id: str
    document_id: str
    kind: MemoryKind
    title: str
    heading: str
    source_ref: str
    markdown_path: str | None
    content: str
    score: float
    latent_sim: float
    updated_at: int


def _now_ms() -> int:
    return int(time.time() * 1000)


def _new_doc_id(prefix: str = "mem") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _new_chunk_id(doc_id: str, idx: int) -> str:
    digest = hashlib.sha256(f"{doc_id}#{idx}".encode()).hexdigest()[:16]
    return f"mchk_{digest}"


def _build_or_fts_query(terms: list[str]) -> str | None:
    if not terms:
        return None
    escaped = ['"' + t.replace('"', '""') + '"' for t in terms[:12]]
    return " OR ".join(escaped)


def _split_text_chunks(text: str, *, max_chars: int = 600) -> list[tuple[str, str]]:
    """Split a plain note/fact/episode into compact chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [("", cleaned)]

    chunks: list[tuple[str, str]] = []
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    buf = ""
    for para in paragraphs:
        if buf and len(buf) + 2 + len(para) > max_chars:
            chunks.append(("", buf))
            buf = para
        elif len(para) > max_chars:
            if buf:
                chunks.append(("", buf))
                buf = ""
            sentences = _SENTENCE_SPLIT_RE.split(para)
            cur = ""
            for s in sentences:
                if cur and len(cur) + 1 + len(s) > max_chars:
                    chunks.append(("", cur))
                    cur = s
                else:
                    cur = f"{cur} {s}".strip() if cur else s
            if cur:
                chunks.append(("", cur))
        else:
            buf = f"{buf}\n\n{para}".strip() if buf else para
    if buf:
        chunks.append(("", buf))
    return chunks


class MemoryStore:
    """SQLite WAL + FTS5 + packed float32 Latent Semantic Memory + Offline Markdown Archive."""

    def __init__(
        self,
        db: Database,
        *,
        knowledge_dir: Path,
        encoder: HybridLatentEncoder | None = None,
    ) -> None:
        self._db = db
        self._archive = MarkdownArchive(knowledge_dir)
        self._encoder = encoder or HybridLatentEncoder()

    @property
    def archive(self) -> MarkdownArchive:
        return self._archive

    @property
    def encoder(self) -> HybridLatentEncoder:
        return self._encoder

    # ------------------------------------------------------------------
    # Write Path (Encode-Once Persistent Storage)
    # ------------------------------------------------------------------

    async def upsert_document(
        self,
        *,
        kind: MemoryKind,
        title: str,
        content: str | None = None,
        chunks: list[tuple[str, str]] | None = None,
        source_ref: str = "",
        markdown_path: str | None = None,
        conversation_id: str | None = None,
        summary: str | None = None,
        metadata: dict[str, Any] | None = None,
        importance: float = 1.0,
    ) -> MemoryDocument:
        """Encode chunks once and persist document + float32 latent vectors + FTS5 rows."""
        raw_chunks = chunks if chunks is not None else _split_text_chunks(content or "")
        normalized_chunks = [(h.strip(), c.strip()) for h, c in raw_chunks if c.strip()]
        if not normalized_chunks:
            normalized_chunks = [("", title.strip() or source_ref or "Empty memory")]

        canonical_payload = "\n".join(f"{h}\n{c}" for h, c in normalized_chunks)
        content_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        now = _now_ms()
        doc_summary = (summary or normalized_chunks[0][1][:240]).strip()
        meta_dict = metadata or {}

        # Encode-once check: if same (kind, source_ref) already exists with identical hash
        # and active encoder space, touch timestamp and skip re-encoding!
        existing_id: str | None = None
        if source_ref:
            cursor = await self._db.conn.execute(
                """
                SELECT id, content_hash, created_at, access_count
                FROM memory_documents
                WHERE kind = ? AND source_ref = ?
                LIMIT 1
                """,
                (kind, source_ref),
            )
            row = await cursor.fetchone()
            if row is not None:
                existing_id = str(row["id"])
                if str(row["content_hash"]) == content_hash:
                    async with self._db.write_lock:
                        await self._db.conn.execute(
                            """
                            UPDATE memory_documents
                            SET title = ?, markdown_path = COALESCE(?, markdown_path),
                                summary = ?, metadata_json = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                title,
                                markdown_path,
                                doc_summary,
                                json.dumps(meta_dict, ensure_ascii=False),
                                now,
                                existing_id,
                            ),
                        )
                        await self._db.conn.commit()
                    doc = await self.get_document(existing_id)
                    if doc is not None:
                        return doc

        doc_id = existing_id or _new_doc_id()
        # Encode title + heading + chunk body together so latent vectors carry document context
        encode_inputs = [
            f"{title}\n{heading}\n{body}".strip() if heading else f"{title}\n{body}".strip()
            for heading, body in normalized_chunks
        ]
        vectors: list[EncodedVector] = await self._encoder.encode(encode_inputs)

        async with self._db.write_lock:
            if existing_id:
                await self._db.conn.execute(
                    """
                    UPDATE memory_documents
                    SET title = ?, markdown_path = ?, conversation_id = ?, summary = ?,
                        metadata_json = ?, content_hash = ?, importance = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        title,
                        markdown_path,
                        conversation_id,
                        doc_summary,
                        json.dumps(meta_dict, ensure_ascii=False),
                        content_hash,
                        importance,
                        now,
                        doc_id,
                    ),
                )
                await self._db.conn.execute(
                    "DELETE FROM memory_chunks_fts WHERE document_id = ?",
                    (doc_id,),
                )
                await self._db.conn.execute(
                    "DELETE FROM memory_chunks WHERE document_id = ?",
                    (doc_id,),
                )
            else:
                await self._db.conn.execute(
                    """
                    INSERT INTO memory_documents (
                        id, kind, title, source_ref, markdown_path, conversation_id,
                        summary, metadata_json, content_hash, importance, access_count,
                        created_at, updated_at, last_accessed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        kind,
                        title,
                        source_ref,
                        markdown_path,
                        conversation_id,
                        doc_summary,
                        json.dumps(meta_dict, ensure_ascii=False),
                        content_hash,
                        importance,
                        now,
                        now,
                        now,
                    ),
                )

            for idx, ((heading, body), vec) in enumerate(
                zip(normalized_chunks, vectors, strict=True)
            ):
                cid = _new_chunk_id(doc_id, idx)
                tok_est = max(1, len(body) // 4)
                await self._db.conn.execute(
                    """
                    INSERT INTO memory_chunks (
                        id, document_id, chunk_index, heading, content,
                        vector, encoder_id, dim, token_estimate, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        doc_id,
                        idx,
                        heading,
                        body,
                        pack_vector(vec.values),
                        vec.encoder_id,
                        vec.dim,
                        tok_est,
                        now,
                    ),
                )
                await self._db.conn.execute(
                    """
                    INSERT INTO memory_chunks_fts (
                        chunk_id, document_id, kind, title, heading, content
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (cid, doc_id, kind, title, heading, body),
                )
            await self._db.conn.commit()

        doc = await self.get_document(doc_id)
        assert doc is not None
        return doc

    async def archive_web_page(
        self, page: ExtractedPage
    ) -> tuple[MemoryDocument, ArchivedMarkdownPage]:
        """Transform a visited website to offline Markdown and encode it into latent memory."""
        archived = await self._archive.save_page(page)
        page_chunks = chunk_page(page)
        chunk_pairs = [(c.heading, c.content) for c in page_chunks]
        if not chunk_pairs and page.text.strip():
            chunk_pairs = _split_text_chunks(page.text)

        summary = page.text[:260].replace("\n", " ").strip()
        doc = await self.upsert_document(
            kind="web_page",
            title=page.title or page.domain,
            chunks=chunk_pairs,
            source_ref=page.url,
            markdown_path=archived.relative_path,
            summary=summary,
            metadata={
                "domain": page.domain,
                "published_at": page.published_at,
                "word_count": page.word_count,
                "outline_count": len(page.outline),
            },
            importance=1.15,
        )
        await self._refresh_archive_index()
        logger.info(
            "Archived webpage url_domain=%s words=%d chunks=%d path=%s",
            page.domain,
            page.word_count,
            len(chunk_pairs),
            archived.relative_path,
        )
        return doc, archived

    async def _refresh_archive_index(self) -> None:
        cursor = await self._db.conn.execute(
            """
            SELECT title, source_ref, markdown_path, metadata_json
            FROM memory_documents
            WHERE kind = 'web_page' AND markdown_path IS NOT NULL
            ORDER BY updated_at DESC
            LIMIT 500
            """
        )
        rows = await cursor.fetchall()
        entries: list[tuple[str, str, str, int]] = []
        for r in rows:
            try:
                meta = json.loads(r["metadata_json"] or "{}")
            except json.JSONDecodeError:
                meta = {}
            words = int(meta.get("word_count") or 0)
            entries.append((str(r["title"]), str(r["source_ref"]), str(r["markdown_path"]), words))
        await self._archive.update_index(entries)

    @staticmethod
    def _url_lookup_variants(url: str) -> list[str]:
        """Generate normalized URL variants (slash, fragment, www) for fast offline hits."""
        from urllib.parse import urlparse, urlunparse

        raw = url.strip()
        if not raw:
            return []
        variants: list[str] = []

        def _add(v: str) -> None:
            if v and v not in variants:
                variants.append(v)

        _add(raw)
        _add(raw.rstrip("/"))
        try:
            p = urlparse(raw)
            if p.scheme in ("http", "https") and p.netloc:
                no_frag = urlunparse((p.scheme, p.netloc, p.path, p.params, p.query, ""))
                _add(no_frag)
                _add(no_frag.rstrip("/"))
                if not p.path.endswith("/"):
                    _add(no_frag + "/")
                # Also match www. vs bare domain variants
                host = p.netloc.lower()
                alt_host = host.removeprefix("www.") if host.startswith("www.") else f"www.{host}"
                alt = urlunparse((p.scheme, alt_host, p.path, p.params, p.query, ""))
                _add(alt)
                _add(alt.rstrip("/"))
        except Exception:
            pass
        return variants

    async def get_offline_web_page(self, url: str) -> tuple[MemoryDocument, str] | None:
        """Load a previously archived webpage's full offline Markdown by normalized URL."""
        variants = self._url_lookup_variants(url)
        if not variants:
            return None
        placeholders = ",".join("?" for _ in variants)
        cursor = await self._db.conn.execute(
            f"""
            SELECT * FROM memory_documents
            WHERE kind = 'web_page' AND source_ref IN ({placeholders})
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            variants,
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        doc = self._row_to_doc(row)
        if not doc.markdown_path:
            return None
        md = await self._archive.read_markdown(doc.markdown_path)
        if md is None:
            return None
        return doc, md

    async def save_fact(
        self,
        *,
        title: str,
        content: str,
        key: str | None = None,
        conversation_id: str | None = None,
        importance: float = 1.5,
    ) -> MemoryDocument:
        """Persist a durable user fact or preference in latent semantic memory."""
        norm_key = (
            key
            or f"fact:manual:{hashlib.sha256(content.strip().lower().encode()).hexdigest()[:12]}"
        )
        return await self.upsert_document(
            kind="fact",
            title=title.strip() or "Saved Memory",
            content=content.strip(),
            source_ref=norm_key,
            conversation_id=conversation_id,
            importance=importance,
        )

    async def ingest_turn(
        self,
        *,
        conversation_id: str,
        message_id: str,
        user_text: str,
        assistant_text: str,
        citations: list[CitationPart] | None = None,
    ) -> dict[str, int]:
        """Extract durable user facts + store turn episode into latent memory (zero LLM calls)."""
        facts_saved = 0
        for fact in extract_user_facts(user_text):
            await self.upsert_document(
                kind="fact",
                title=fact.title,
                content=fact.content,
                source_ref=fact.key,
                conversation_id=conversation_id,
                importance=fact.importance,
            )
            facts_saved += 1

        episodes_saved = 0
        digest = build_episode_digest(
            user_text=user_text,
            assistant_text=assistant_text,
            citations=citations,
        )
        if digest is not None:
            title, body = digest
            await self.upsert_document(
                kind="episode",
                title=title,
                content=body,
                source_ref=f"{conversation_id}:{message_id}",
                conversation_id=conversation_id,
                metadata={"message_id": message_id},
                importance=1.0,
            )
            episodes_saved = 1

        return {"facts_saved": facts_saved, "episodes_saved": episodes_saved}

    # ------------------------------------------------------------------
    # Rolling Conversation Summaries (Long-History Compaction)
    # ------------------------------------------------------------------

    async def get_conversation_summary(
        self, conversation_id: str
    ) -> tuple[str, int, str | None] | None:
        cursor = await self._db.conn.execute(
            """
            SELECT summary_text, covered_message_count, covered_until_message_id
            FROM conversation_summaries
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return (
            str(row["summary_text"]),
            int(row["covered_message_count"]),
            str(row["covered_until_message_id"]) if row["covered_until_message_id"] else None,
        )

    async def save_conversation_summary(
        self,
        *,
        conversation_id: str,
        summary_text: str,
        covered_message_count: int,
        covered_until_message_id: str | None,
    ) -> None:
        now = _now_ms()
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO conversation_summaries (
                    conversation_id, summary_text, covered_message_count,
                    covered_until_message_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    summary_text = excluded.summary_text,
                    covered_message_count = excluded.covered_message_count,
                    covered_until_message_id = excluded.covered_until_message_id,
                    updated_at = excluded.updated_at
                """,
                (
                    conversation_id,
                    summary_text,
                    covered_message_count,
                    covered_until_message_id,
                    now,
                ),
            )
            await self._db.conn.commit()

    # ------------------------------------------------------------------
    # Read Path (Memorilla Query-Dependent Latent Retrieval + Compression)
    # ------------------------------------------------------------------

    async def recall(
        self,
        query: str,
        *,
        kinds: list[MemoryKind] | None = None,
        exclude_conversation_id: str | None = None,
        top_k: int = 5,
        max_chars: int = 1000,
        min_score: float = 0.20,
    ) -> list[MemoryHit]:
        """Retrieve and compress query-dependent latent memories within a fixed char budget."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        terms = extract_query_terms(cleaned_query)
        fts_expr = _build_or_fts_query(terms)
        wants_list = is_list_query(cleaned_query)

        # 1. Gather candidate chunks from FTS5 BM25 + recent/important latent pool
        bm25_by_chunk: dict[str, float] = {}
        candidate_rows: dict[str, dict[str, Any]] = {}

        kind_filter_sql = ""
        kind_params: list[Any] = []
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            kind_filter_sql = f" AND d.kind IN ({placeholders})"
            kind_params = list(kinds)

        if fts_expr:
            sql_fts = f"""
                SELECT
                    c.id, c.document_id, c.heading, c.content, c.vector, c.encoder_id, c.dim,
                    d.kind, d.title, d.source_ref, d.markdown_path, d.conversation_id,
                    d.importance, d.updated_at,
                    bm25(memory_chunks_fts, 2.0, 1.5, 1.0) AS rank
                FROM memory_chunks_fts
                JOIN memory_chunks c ON c.id = memory_chunks_fts.chunk_id
                JOIN memory_documents d ON d.id = c.document_id
                WHERE memory_chunks_fts MATCH ?
                {kind_filter_sql}
                ORDER BY rank ASC
                LIMIT 60
            """
            cursor = await self._db.conn.execute(sql_fts, [fts_expr, *kind_params])
            for row in await cursor.fetchall():
                cid = str(row["id"])
                raw_bm25 = abs(float(row["rank"])) if row["rank"] is not None else 0.0
                bm25_by_chunk[cid] = raw_bm25 / (raw_bm25 + 3.0) if raw_bm25 > 0 else 0.0
                candidate_rows[cid] = dict(row)

        # Latent pool: always scan durable facts + recent web pages & episodes for semantic recall
        # even when exact FTS keywords do not match!
        sql_pool = f"""
            SELECT
                c.id, c.document_id, c.heading, c.content, c.vector, c.encoder_id, c.dim,
                d.kind, d.title, d.source_ref, d.markdown_path, d.conversation_id,
                d.importance, d.updated_at
            FROM memory_chunks c
            JOIN memory_documents d ON d.id = c.document_id
            WHERE 1=1
            {kind_filter_sql}
            ORDER BY
                CASE WHEN d.kind = 'fact' THEN 0 ELSE 1 END ASC,
                d.updated_at DESC
            LIMIT 350
        """
        cursor = await self._db.conn.execute(sql_pool, kind_params)
        for row in await cursor.fetchall():
            cid = str(row["id"])
            if cid not in candidate_rows:
                candidate_rows[cid] = dict(row)

        if not candidate_rows:
            return []

        # 2. Encode query once per distinct vector space present in candidates
        query_vecs_by_space: dict[str, EncodedVector] = {}
        spaces = {str(r["encoder_id"]) for r in candidate_rows.values()}
        for space in spaces:
            query_vecs_by_space[space] = await self._encoder.encode_for_space(cleaned_query, space)

        now_ms = _now_ms()
        scored: list[tuple[float, float, Any, dict[str, Any]]] = []

        for cid, row in candidate_rows.items():
            # Avoid echoing the current conversation's own episodes back into its sliding window
            if (
                exclude_conversation_id
                and row["kind"] == "episode"
                and row["conversation_id"] == exclude_conversation_id
            ):
                continue

            space = str(row["encoder_id"])
            qvec = query_vecs_by_space.get(space)
            chunk_vec = unpack_vector(row["vector"])
            latent_sim = (
                max(0.0, cosine_similarity(qvec.values, chunk_vec))
                if (qvec is not None and len(chunk_vec) == qvec.dim)
                else 0.0
            )
            bm25_norm = bm25_by_chunk.get(cid, 0.0)

            combined_lower = f"{row['title']} {row['heading']} {row['content']}".lower()
            if terms:
                matched = sum(1 for t in terms if t in combined_lower)
                coverage = matched / len(terms)
            else:
                coverage = 0.0

            # Ignore completely unrelated memories
            if latent_sim < 0.08 and bm25_norm == 0.0 and coverage == 0.0:
                continue

            kind_boost = 0.07 if row["kind"] == "fact" else 0.0
            heading_str = str(row["heading"] or "")
            outline_boost = (
                0.18 if (wants_list and heading_str.startswith("Complete List / Outline")) else 0.0
            )

            age_days = max(0.0, (now_ms - int(row["updated_at"])) / 86_400_000)
            recency_boost = 0.05 if age_days < 7.0 else (0.02 if age_days < 30.0 else 0.0)

            importance = max(0.8, min(1.5, float(row["importance"] or 1.0)))
            raw_score = (
                (latent_sim * 0.54)
                + (bm25_norm * 0.24)
                + (coverage * 0.22)
                + kind_boost
                + outline_boost
                + recency_boost
            ) * (0.85 + 0.15 * importance)

            if raw_score >= min_score:
                scored.append((round(raw_score, 4), round(latent_sim, 4), chunk_vec, row))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)

        # 3. MMR-style diversity selection + strict Memorilla fixed character budget
        selected: list[MemoryHit] = []
        selected_vecs: list[tuple[str, Any]] = []
        doc_counts: dict[str, int] = {}
        used_chars = 0
        touched_doc_ids: set[str] = set()

        for score, latent_sim, chunk_vec, row in scored:
            if len(selected) >= top_k:
                break
            doc_id = str(row["document_id"])
            if doc_counts.get(doc_id, 0) >= 2:
                continue

            # Diversity check: skip near-duplicate chunks in the same latent vector space
            space = str(row["encoder_id"])
            is_redundant = False
            for prev_space, prev_vec in selected_vecs:
                if prev_space == space and cosine_similarity(chunk_vec, prev_vec) > 0.86:
                    is_redundant = True
                    break
            if is_redundant:
                continue

            content = str(row["content"]).strip()
            remaining = max_chars - used_chars
            if selected and remaining < 120:
                break

            # Compress individual chunk smoothly if it exceeds remaining memory budget
            chunk_cap = min(max(180, remaining - 60), 480)
            if len(content) > chunk_cap:
                cut = content[:chunk_cap]
                nl = cut.rfind("\n")
                content = (cut[:nl] if nl > chunk_cap // 2 else cut).rstrip() + "..."

            used_chars += len(content) + len(str(row["title"])) + 40
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            selected_vecs.append((space, chunk_vec))
            touched_doc_ids.add(doc_id)

            selected.append(
                MemoryHit(
                    chunk_id=str(row["id"]),
                    document_id=doc_id,
                    kind=row["kind"],
                    title=str(row["title"]),
                    heading=str(row["heading"] or ""),
                    source_ref=str(row["source_ref"] or ""),
                    markdown_path=str(row["markdown_path"]) if row["markdown_path"] else None,
                    content=content,
                    score=score,
                    latent_sim=latent_sim,
                    updated_at=int(row["updated_at"]),
                )
            )

        if touched_doc_ids:
            async with self._db.write_lock:
                for did in touched_doc_ids:
                    await self._db.conn.execute(
                        """
                        UPDATE memory_documents
                        SET access_count = access_count + 1, last_accessed_at = ?
                        WHERE id = ?
                        """,
                        (now_ms, did),
                    )
                await self._db.conn.commit()

        return selected

    async def build_memory_overview(
        self,
        *,
        exclude_conversation_id: str | None = None,
        max_chars: int = 950,
    ) -> str:
        """Build a concise, fixed-budget overview of saved chats, user facts, and offline archive.

        Used automatically when the user asks meta-questions about memory/chat history
        (e.g. 'Is your history turned on? Do you know what chats we have had?').
        """
        lines: list[str] = [
            "Persistent Local Chat History & Latent Memory Status: ENABLED "
            "(SQLite conversations + Memorilla latent memory + offline Markdown web archive)."
        ]
        used = len(lines[0])

        def _append(line: str) -> bool:
            nonlocal used
            if used + len(line) + 1 > max_chars and len(lines) > 2:
                return False
            lines.append(line)
            used += len(line) + 1
            return True

        # 1. Durable user facts
        facts = await self.list_documents(kind="fact", limit=6)
        if facts:
            _append(f"Remembered User Facts ({len(facts)}):")
            for fdoc in facts:
                summary = " ".join((fdoc.summary or fdoc.title).split())[:130]
                if not _append(f"- {fdoc.title}: {summary}"):
                    break

        # 2. Saved conversations in SQLite (with message counts)
        if exclude_conversation_id:
            cursor = await self._db.conn.execute(
                """
                SELECT c.id, c.title, c.updated_at, COUNT(m.id) AS msg_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.archived = 0 AND c.id != ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT 10
                """,
                (exclude_conversation_id,),
            )
        else:
            cursor = await self._db.conn.execute(
                """
                SELECT c.id, c.title, c.updated_at, COUNT(m.id) AS msg_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.archived = 0
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT 10
                """
            )
        conv_rows = await cursor.fetchall()
        if conv_rows:
            _append(f"Saved Past Conversations ({len(conv_rows)} shown):")
            for r in conv_rows:
                title = " ".join(str(r["title"] or "New Chat").split())[:80]
                cnt = int(r["msg_count"] or 0)
                if not _append(f'- "{title}" ({cnt} messages)'):
                    break
        else:
            _append("Saved Past Conversations: None yet besides this current chat.")

        # 3. Recent past chat episode digests (gives topic context beyond titles)
        episodes = await self.list_documents(kind="episode", limit=5)
        other_eps = [
            e
            for e in episodes
            if not (exclude_conversation_id and e.conversation_id == exclude_conversation_id)
        ]
        if other_eps:
            _append("Recent Past Chat Highlights:")
            for ep in other_eps[:4]:
                digest = " ".join((ep.summary or ep.title).split())[:140]
                if not _append(f"- {ep.title}: {digest}"):
                    break

        # 4. Offline archived Markdown web pages
        web_pages = await self.list_documents(kind="web_page", limit=6)
        c_web = await self._db.conn.execute(
            "SELECT COUNT(*) AS cnt FROM memory_documents WHERE kind = 'web_page'"
        )
        web_row = await c_web.fetchone()
        total_web = int(web_row["cnt"]) if web_row else len(web_pages)
        if total_web > 0:
            _append(f"Offline Archived Websites ({total_web} total in local Markdown archive):")
            for wp in web_pages[:5]:
                domain = str(wp.metadata.get("domain") or "")
                suffix = f" ({domain})" if domain else ""
                if not _append(f"- {wp.title[:75]}{suffix}"):
                    break

        return "\n".join(lines)

    async def format_durable_facts_brief(self, *, limit: int = 3, max_chars: int = 240) -> str:
        """Return a tiny baseline block of durable user facts for cross-chat continuity."""
        facts = await self.list_documents(kind="fact", limit=limit)
        if not facts:
            return ""
        lines = ["Remembered User Facts:"]
        used = len(lines[0])
        for fdoc in facts:
            body = " ".join((fdoc.summary or fdoc.title).split())[:120]
            entry = f"- {fdoc.title}: {body}"
            if used + len(entry) + 1 > max_chars and len(lines) > 1:
                break
            lines.append(entry)
            used += len(entry) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    # ------------------------------------------------------------------
    # CRUD & Introspection
    # ------------------------------------------------------------------

    async def get_document(self, doc_id: str) -> MemoryDocument | None:
        cursor = await self._db.conn.execute(
            "SELECT * FROM memory_documents WHERE id = ?",
            (doc_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_doc(row) if row is not None else None

    async def list_documents(
        self,
        *,
        kind: MemoryKind | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[MemoryDocument]:
        if kind:
            cursor = await self._db.conn.execute(
                """
                SELECT * FROM memory_documents
                WHERE kind = ?
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (kind, limit, offset),
            )
        else:
            cursor = await self._db.conn.execute(
                """
                SELECT * FROM memory_documents
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
        rows = await cursor.fetchall()
        return [self._row_to_doc(r) for r in rows]

    async def delete_document(self, doc_id: str, *, delete_file: bool = True) -> bool:
        doc = await self.get_document(doc_id)
        if doc is None:
            return False
        async with self._db.write_lock:
            await self._db.conn.execute(
                "DELETE FROM memory_chunks_fts WHERE document_id = ?",
                (doc_id,),
            )
            cursor = await self._db.conn.execute(
                "DELETE FROM memory_documents WHERE id = ?",
                (doc_id,),
            )
            await self._db.conn.commit()
            deleted = cursor.rowcount > 0

        if deleted and delete_file and doc.markdown_path:
            await self._archive.delete_markdown(doc.markdown_path)
            if doc.kind == "web_page":
                await self._refresh_archive_index()
        return deleted

    async def stats(self) -> dict[str, Any]:
        cursor = await self._db.conn.execute(
            "SELECT kind, COUNT(*) AS cnt FROM memory_documents GROUP BY kind"
        )
        by_kind = {str(r["kind"]): int(r["cnt"]) for r in await cursor.fetchall()}
        c_chunks = await self._db.conn.execute("SELECT COUNT(*) AS cnt FROM memory_chunks")
        chunk_row = await c_chunks.fetchone()
        c_sum = await self._db.conn.execute("SELECT COUNT(*) AS cnt FROM conversation_summaries")
        sum_row = await c_sum.fetchone()
        return {
            "total_documents": sum(by_kind.values()),
            "by_kind": by_kind,
            "total_chunks": int(chunk_row["cnt"]) if chunk_row else 0,
            "conversation_summaries": int(sum_row["cnt"]) if sum_row else 0,
            "active_encoder": self._encoder.active_encoder_id,
            "knowledge_dir": str(self._archive.root),
        }

    @staticmethod
    def _row_to_doc(row: Any) -> MemoryDocument:
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            meta = {}
        return MemoryDocument(
            id=str(row["id"]),
            kind=row["kind"],
            title=str(row["title"]),
            source_ref=str(row["source_ref"] or ""),
            markdown_path=str(row["markdown_path"]) if row["markdown_path"] else None,
            conversation_id=str(row["conversation_id"]) if row["conversation_id"] else None,
            summary=str(row["summary"] or ""),
            metadata=meta if isinstance(meta, dict) else {},
            importance=float(row["importance"] or 1.0),
            access_count=int(row["access_count"] or 0),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
            last_accessed_at=int(row["last_accessed_at"]),
        )


def format_memory_context(hits: list[MemoryHit], *, max_chars: int = 1000) -> str:
    """Format query-dependent recalled memories into a compact, fixed-budget context block."""
    if not hits:
        return ""
    lines = ["Relevant Long-Term Memory (offline local store):"]
    used = len(lines[0])
    for hit in hits:
        if hit.kind == "fact":
            tag = "User Fact"
        elif hit.kind == "web_page":
            tag = f"Archived Web: {hit.title}"
        elif hit.kind == "episode":
            tag = f"Past Chat: {hit.title}"
        else:
            tag = f"Note: {hit.title}"

        body = " ".join(hit.content.split())
        entry = f"- [{tag}] {body}"
        if hit.kind == "web_page" and hit.source_ref:
            entry += f" (source: {hit.source_ref})"
        if used + len(entry) + 1 > max_chars and len(lines) > 1:
            break
        lines.append(entry)
        used += len(entry) + 1
    return "\n".join(lines) if len(lines) > 1 else ""
