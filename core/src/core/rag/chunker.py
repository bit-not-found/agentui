"""Section-aware overlapping text chunker for small-context Web-RAG."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

from core.rag.extractor import ExtractedPage

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TextChunk:
    id: str
    url: str
    domain: str
    title: str
    heading: str
    chunk_index: int
    content: str
    is_snippet: bool
    published_at: str | None
    fetched_at: int


def _chunk_id(url: str, chunk_index: int, is_snippet: bool) -> str:
    prefix = "snip" if is_snippet else "chk"
    digest = hashlib.sha256(f"{url}#{prefix}#{chunk_index}".encode()).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _tail_on_word_boundary(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return text.strip()
    tail = text[-overlap_chars:]
    # Advance past any partial leading word so the overlap starts cleanly.
    space_idx = tail.find(" ")
    if space_idx != -1 and space_idx < len(tail) - 10:
        tail = tail[space_idx + 1 :]
    return tail.strip()


def _split_long_paragraph(paragraph: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(paragraph) <= target_chars:
        return [paragraph]

    sentences = _SENTENCE_SPLIT_RE.split(paragraph)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > target_chars:
            # Hard split very long unbroken text on spaces
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            step = max(100, target_chars - overlap_chars)
            while start < len(sentence):
                piece = sentence[start : start + target_chars].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        if current and len(current) + 1 + len(sentence) > target_chars:
            chunks.append(current.strip())
            tail = _tail_on_word_boundary(current, overlap_chars)
            current = f"{tail} {sentence}".strip() if tail else sentence
        else:
            current = f"{current} {sentence}".strip() if current else sentence

    if current:
        chunks.append(current.strip())
    return chunks


def chunk_page(
    page: ExtractedPage,
    *,
    target_chars: int = 650,
    overlap_chars: int = 80,
    max_chunks: int = 250,
    fetched_at: int | None = None,
) -> list[TextChunk]:
    """Split an extracted page into self-contained, heading-aware chunks.

    For listicles / multi-section pages (>= 5 headings), also emits an indexed
    Complete List / Outline chunk so RAG queries like "top 50 movies" retrieve
    the full numbered list of items instead of only 2 isolated paragraphs!
    """
    ts = fetched_at or int(time.time() * 1000)
    chunks: list[TextChunk] = []
    idx = 0

    if len(page.outline) >= 5:
        outline_lines = [f"{i}. {heading}" for i, heading in enumerate(page.outline, 1)]
        # Split very large outlines (e.g. 100+ items) into clean ~1800-char numbered blocks
        block: list[str] = []
        block_len = 0
        part_num = 1
        for line in outline_lines:
            if block and block_len + len(line) + 1 > 1800:
                chunks.append(
                    TextChunk(
                        id=_chunk_id(page.url, idx, is_snippet=False),
                        url=page.url,
                        domain=page.domain,
                        title=page.title,
                        heading=f"Complete List / Outline (Part {part_num})",
                        chunk_index=idx,
                        content="\n".join(block),
                        is_snippet=False,
                        published_at=page.published_at,
                        fetched_at=ts,
                    )
                )
                idx += 1
                part_num += 1
                block = []
                block_len = 0
            block.append(line)
            block_len += len(line) + 1
        if block:
            heading_label = (
                "Complete List / Outline"
                if part_num == 1
                else f"Complete List / Outline (Part {part_num})"
            )
            chunks.append(
                TextChunk(
                    id=_chunk_id(page.url, idx, is_snippet=False),
                    url=page.url,
                    domain=page.domain,
                    title=page.title,
                    heading=heading_label,
                    chunk_index=idx,
                    content="\n".join(block),
                    is_snippet=False,
                    published_at=page.published_at,
                    fetched_at=ts,
                )
            )
            idx += 1

    for section in page.sections:
        paragraphs = [p.strip() for p in section.text.split("\n\n") if p.strip()]
        buffer = ""

        def _emit(text: str, heading: str) -> None:
            nonlocal idx
            cleaned = text.strip()
            if not cleaned or len(chunks) >= max_chunks:
                return
            chunks.append(
                TextChunk(
                    id=_chunk_id(page.url, idx, is_snippet=False),
                    url=page.url,
                    domain=page.domain,
                    title=page.title,
                    heading=heading,
                    chunk_index=idx,
                    content=cleaned,
                    is_snippet=False,
                    published_at=page.published_at,
                    fetched_at=ts,
                )
            )
            idx += 1

        for para in paragraphs:
            if len(chunks) >= max_chunks:
                break
            if len(para) > target_chars:
                if buffer:
                    _emit(buffer, section.heading)
                    buffer = ""
                for sub in _split_long_paragraph(para, target_chars, overlap_chars):
                    _emit(sub, section.heading)
                continue

            if buffer and len(buffer) + 2 + len(para) > target_chars:
                _emit(buffer, section.heading)
                overlap = _tail_on_word_boundary(buffer, overlap_chars)
                buffer = f"{overlap}\n{para}".strip() if overlap else para
            else:
                buffer = f"{buffer}\n\n{para}".strip() if buffer else para

        if buffer and len(chunks) < max_chunks:
            _emit(buffer, section.heading)

        if len(chunks) >= max_chunks:
            break

    return chunks
