"""Section-aware overlapping text chunker for small-context Web-RAG."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from core.rag.extractor import ExtractedPage, is_boilerplate_snippet

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_CHUNK_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


@dataclass(frozen=True)
class ScoredPassage:
    """A 300-500 token passage scored against a query via BM25 + keyword overlap."""

    chunk_index: int
    heading: str
    content: str
    token_estimate: int
    score: float


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~1.3 tokens per whitespace word)."""
    words = len(text.split())
    return max(1, int(round(words * 1.3))) if words else 0


def _tokenize_for_bm25(text: str) -> list[str]:
    return [
        tok.lower()
        for tok in _WORD_RE.findall(text)
        if len(tok) > 1 and tok.lower() not in _CHUNK_STOPWORDS
    ]


def chunk_page_passages(
    page: ExtractedPage,
    *,
    min_tokens: int = 300,
    max_tokens: int = 500,
    overlap_tokens: int = 45,
) -> list[tuple[str, str]]:
    """Split an extracted page into ~300-500 token passages preserving section headings."""
    max_words = max(80, int(max_tokens / 1.3))
    min_words = max(40, int(min_tokens / 1.3))
    overlap_words = max(10, int(overlap_tokens / 1.3))

    passages: list[tuple[str, str]] = []
    sections = page.sections or []
    if not sections and page.text.strip():
        from core.rag.extractor import ExtractedSection

        sections = [ExtractedSection(heading=page.title, text=page.text)]

    buf_heading = ""
    buf_words: list[str] = []
    buf_parts: list[str] = []

    def _flush() -> None:
        nonlocal buf_words, buf_parts, buf_heading
        if not buf_parts:
            return
        text = "\n\n".join(buf_parts).strip()
        if text and not is_boilerplate_snippet(text):
            passages.append((buf_heading, text))
        buf_words = []
        buf_parts = []

    for sec in sections:
        paragraphs = [p.strip() for p in sec.text.split("\n\n") if p.strip()]
        if not paragraphs:
            continue
        # If starting a new major section and buffer already hit min_words, flush cleanly
        if buf_parts and len(buf_words) >= min_words and sec.heading != buf_heading:
            _flush()
        if not buf_parts:
            buf_heading = sec.heading

        for para in paragraphs:
            if is_boilerplate_snippet(para):
                continue
            p_words = para.split()
            if len(p_words) > max_words:
                # Flush accumulated buffer first
                if buf_parts:
                    _flush()
                    buf_heading = sec.heading
                # Split oversized paragraph on sentence boundaries into ~300-500 token windows
                sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
                cur_sents: list[str] = []
                cur_w = 0
                for sent in sentences:
                    sw = len(sent.split())
                    if sw > max_words:
                        if cur_sents:
                            passages.append((sec.heading, " ".join(cur_sents)))
                            cur_sents = []
                            cur_w = 0
                        # Hard word-window split for unbroken giant blocks
                        raw_w = sent.split()
                        step = max(50, max_words - overlap_words)
                        for start in range(0, len(raw_w), step):
                            piece = " ".join(raw_w[start : start + max_words]).strip()
                            if piece:
                                passages.append((sec.heading, piece))
                        continue
                    if cur_sents and cur_w + sw > max_words:
                        chunk_txt = " ".join(cur_sents).strip()
                        passages.append((sec.heading, chunk_txt))
                        tail = " ".join(chunk_txt.split()[-overlap_words:])
                        cur_sents = [tail, sent] if tail else [sent]
                        cur_w = len(tail.split()) + sw
                    else:
                        cur_sents.append(sent)
                        cur_w += sw
                if cur_sents:
                    passages.append((sec.heading, " ".join(cur_sents).strip()))
                continue

            if buf_parts and len(buf_words) + len(p_words) > max_words:
                prev_text = "\n\n".join(buf_parts)
                _flush()
                buf_heading = sec.heading
                tail = " ".join(prev_text.split()[-overlap_words:]).strip()
                if tail:
                    buf_parts = [tail, para]
                    buf_words = tail.split() + p_words
                else:
                    buf_parts = [para]
                    buf_words = list(p_words)
            else:
                if not buf_parts:
                    buf_heading = sec.heading
                buf_parts.append(para)
                buf_words.extend(p_words)

    _flush()
    return passages


def score_and_select_chunks(
    page: ExtractedPage,
    query: str,
    *,
    min_tokens: int = 300,
    max_tokens: int = 500,
    top_k: int = 5,
    reranker: Callable[[str, list[str]], list[float]] | None = None,
) -> list[ScoredPassage]:
    """Chunk a page into 300-500 token passages and return top 3-5 by BM25/keyword overlap."""
    raw_passages = chunk_page_passages(
        page,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
    )
    if not raw_passages:
        return []

    k_limit = min(max(top_k, 1), 5)
    q_terms = _tokenize_for_bm25(query)
    if not q_terms:
        return [
            ScoredPassage(
                chunk_index=i,
                heading=heading,
                content=content,
                token_estimate=estimate_tokens(content),
                score=round(1.0 / (i + 1), 4),
            )
            for i, (heading, content) in enumerate(raw_passages[:k_limit])
        ]

    # Optional pluggable local reranker (e.g. cross-encoder if caller provides one)
    if reranker is not None:
        try:
            rr_scores = reranker(query, [c for _, c in raw_passages])
            if len(rr_scores) == len(raw_passages):
                ranked = sorted(
                    enumerate(zip(raw_passages, rr_scores, strict=True)),
                    key=lambda item: item[1][1],
                    reverse=True,
                )
                return [
                    ScoredPassage(
                        chunk_index=idx,
                        heading=heading,
                        content=content,
                        token_estimate=estimate_tokens(content),
                        score=round(float(sc), 4),
                    )
                    for idx, ((heading, content), sc) in ranked[:k_limit]
                ]
        except Exception:
            pass

    # Pure-Python Okapi BM25 + exact keyword coverage + heading match bonus
    doc_tokens = [_tokenize_for_bm25(f"{h} {c}") for h, c in raw_passages]
    n_docs = len(doc_tokens)
    avgdl = sum(len(dt) for dt in doc_tokens) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for tok in set(dt):
            df[tok] += 1

    k1 = 1.5
    b = 0.75
    unique_q = list(dict.fromkeys(q_terms))
    q_phrase = " ".join(unique_q)

    scored: list[ScoredPassage] = []
    for idx, ((heading, content), toks) in enumerate(zip(raw_passages, doc_tokens, strict=True)):
        tf = Counter(toks)
        dl = len(toks) or 1
        bm25 = 0.0
        for qt in unique_q:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            bm25 += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))

        combined_lower = f"{heading} {content}".lower()
        overlap = sum(1 for qt in unique_q if qt in combined_lower) / max(len(unique_q), 1)
        heading_hits = (
            sum(1 for qt in unique_q if qt in heading.lower()) / max(len(unique_q), 1)
            if heading
            else 0.0
        )
        phrase_bonus = 0.5 if (len(unique_q) >= 2 and q_phrase in combined_lower) else 0.0
        lead_tiebreak = 0.08 if idx == 0 else (0.04 if idx == 1 else 0.0)
        total_score = round(
            bm25 + (overlap * 2.0) + (heading_hits * 1.0) + phrase_bonus + lead_tiebreak,
            4,
        )

        scored.append(
            ScoredPassage(
                chunk_index=idx,
                heading=heading,
                content=content,
                token_estimate=estimate_tokens(content),
                score=total_score,
            )
        )

    scored.sort(key=lambda sp: sp.score, reverse=True)
    return scored[:k_limit]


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
