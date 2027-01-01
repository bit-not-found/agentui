"""Markdown-to-speech cleaning and low-latency progressive sentence chunking for real-time TTS."""

from __future__ import annotations

import re

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CITATION_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+")
_HEADING_PREFIX_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।؟…])\s+")


def clean_text_for_speech(text: str) -> str:
    """Strip Markdown/code noise so TTS speaks natural prose smoothly."""
    if not text:
        return ""
    s = str(text).replace("\r\n", "\n")
    s = _FENCED_CODE_RE.sub(" ", s)
    s = _MD_IMAGE_RE.sub(lambda m: m.group(1).strip() or " ", s)
    s = _MD_LINK_RE.sub(lambda m: m.group(1).strip(), s)
    s = _INLINE_CODE_RE.sub(lambda m: m.group(1), s)
    s = _CITATION_RE.sub("", s)
    s = _URL_RE.sub("", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _TABLE_SEP_RE.sub(" ", s)
    s = _HR_RE.sub(" ", s)
    s = _HEADING_PREFIX_RE.sub("", s)
    s = _LIST_PREFIX_RE.sub("", s)
    s = _BLOCKQUOTE_RE.sub("", s)
    s = _EMPHASIS_RE.sub("", s)
    s = s.replace("|", ", ")

    # Turn paragraph breaks into sentence pauses
    paragraphs: list[str] = []
    for raw_line in s.split("\n"):
        line = _MULTISPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        if line[-1] not in ".!?,;:…":
            line += "."
        paragraphs.append(line)
    return " ".join(paragraphs).strip()


def split_into_realtime_chunks(
    text: str,
    *,
    first_chunk_max_chars: int = 120,
    chunk_max_chars: int = 240,
    clean_markdown: bool = True,
) -> list[str]:
    """Split text into fast progressive chunks with a short first chunk for instant TTFA.

    The first chunk is intentionally compact (~1 short sentence / clause) so audio starts
    playing as quickly as possible while subsequent sentences synthesize in the background.
    """
    cleaned = clean_text_for_speech(text) if clean_markdown else " ".join(text.split())
    if not cleaned:
        return []

    raw_sentences = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(cleaned) if seg.strip()]
    if not raw_sentences:
        return [cleaned]

    chunks: list[str] = []
    buf = ""

    def _limit() -> int:
        return first_chunk_max_chars if not chunks else chunk_max_chars

    for sentence in raw_sentences:
        limit = _limit()
        if len(sentence) > limit:
            # Flush current buffer first
            if buf:
                chunks.append(buf)
                buf = ""
                limit = _limit()
            # Split long sentence along commas/semicolons/words cleanly
            subparts = re.split(r"(?<=[,;:])\s+", sentence)
            sub_buf = ""
            for part in subparts:
                if len(part) > limit:
                    if sub_buf:
                        chunks.append(sub_buf)
                        sub_buf = ""
                        limit = _limit()
                    words = part.split()
                    word_buf = ""
                    for word in words:
                        cand = f"{word_buf} {word}".strip()
                        if len(cand) <= limit or not word_buf:
                            word_buf = cand
                        else:
                            chunks.append(word_buf)
                            limit = _limit()
                            word_buf = word
                    if word_buf:
                        sub_buf = word_buf
                else:
                    cand = f"{sub_buf} {part}".strip()
                    if len(cand) <= limit or not sub_buf:
                        sub_buf = cand
                    else:
                        chunks.append(sub_buf)
                        limit = _limit()
                        sub_buf = part
            if sub_buf:
                buf = sub_buf
            continue

        candidate = f"{buf} {sentence}".strip()
        if len(candidate) <= limit or not buf:
            buf = candidate
        else:
            chunks.append(buf)
            buf = sentence

    if buf:
        chunks.append(buf)

    return [c.strip() for c in chunks if c.strip()]
