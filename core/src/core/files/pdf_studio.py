"""Local PDF Book & Study Studio engine: page rendering, outline/search, and SQLite study store.

Provides:
- Fast local page-to-PNG rendering via Poppler (`pdftoppm`) with atomic per-file disk cache
- PDF metadata, chapter outline (TOC), per-page text extraction, and full-book search via `pypdf`
- Persistent SQLite store (`PdfStudyStore`) for last-read page/scroll/zoom/theme, bookmarks,
  and page-linked or book-wide study notes + Markdown study guide export
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pypdf import PdfReader

from core.store.db import Database

logger = logging.getLogger(__name__)

PdfLayoutTheme = str
PdfPaperTone = Literal["original", "warm", "parchment", "dark", "midnight", "light", "sepia"]
PdfNotebookPaper = Literal["lined", "dot", "grid", "blank"]
PdfAccentColor = Literal["amber", "rose", "emerald", "violet", "sky"]
PdfNoteKind = Literal["note", "highlight", "question", "summary"]

_ALLOWED_DPIS: tuple[int, ...] = (72, 96, 120, 144, 180, 216)
_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_THEME_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_WS_RE = re.compile(r"\s+")
_BARE_PAGE_NUM_RE = re.compile(r"^(?:page\s*)?\d{1,5}(?:\s*(?:/|of)\s*\d{1,5})?$", re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"^(?:[•◦▪▫‣●○–—\-*]|\d{1,3}[.)]|[a-zA-Z][.)])\s+")
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:(?:chapter|part|section|appendix|unit|module)\s+[0-9ivxlcdm]+[\s:.—-]*.*|"
    r"\d{1,2}(?:\.\d{1,2}){0,2}\s+[A-Z][^\n]{2,80})$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PdfPageMarkdown:
    """Clean Markdown extracted for a single 1-based PDF page."""

    page: int
    markdown: str
    word_count: int = 0
    is_image_page: bool = False


@dataclass(frozen=True)
class PdfOutlineItem:
    title: str
    page: int
    level: int = 0


@dataclass(frozen=True)
class PdfMetadata:
    total_pages: int
    title: str = ""
    author: str = ""
    page_aspect_ratio: float = 0.7727
    outline: list[PdfOutlineItem] = field(default_factory=list)
    has_renderer: bool = False


@dataclass(frozen=True)
class PdfSearchMatch:
    page: int
    snippet: str
    count: int


@dataclass(frozen=True)
class PdfReadingState:
    file_id: str
    last_page: int = 1
    total_pages: int = 0
    scroll_ratio: float = 0.0
    zoom: float = 1.0
    theme: PdfLayoutTheme = "scroll"
    paper_tone: PdfPaperTone = "original"
    notebook_paper: PdfNotebookPaper = "lined"
    cover_solo: bool = True
    reading_seconds: int = 0
    updated_at: int = 0


@dataclass(frozen=True)
class PdfBookmark:
    id: str
    file_id: str
    page: int
    label: str
    color: PdfAccentColor
    created_at: int


@dataclass(frozen=True)
class PdfNote:
    id: str
    file_id: str
    page: int
    title: str
    content: str
    quote: str
    color: PdfAccentColor
    kind: PdfNoteKind
    pinned: bool
    created_at: int
    updated_at: int


def has_pdf_renderer() -> bool:
    """Return True when local `pdftoppm` (Poppler) is available for high-DPI page rendering."""
    return shutil.which("pdftoppm") is not None


def _snap_dpi(dpi: int) -> int:
    return min(_ALLOWED_DPIS, key=lambda d: abs(d - int(dpi)))


def _safe_file_id(file_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("", file_id or "")
    if not cleaned:
        raise ValueError("Invalid file_id")
    return cleaned[:64]


def _extract_outline_recursive(
    reader: PdfReader,
    items: Sequence[Any],
    *,
    level: int = 0,
    out: list[PdfOutlineItem],
    max_items: int = 250,
) -> None:
    for item in items:
        if len(out) >= max_items:
            return
        if isinstance(item, list):
            _extract_outline_recursive(reader, item, level=min(level + 1, 3), out=out)
            continue
        title = str(getattr(item, "title", "") or "").strip()
        if not title:
            continue
        page_num: int | None = None
        with contextlib.suppress(Exception):
            idx = reader.get_destination_page_number(item)
            if isinstance(idx, int) and idx >= 0:
                page_num = idx + 1
        if page_num is not None:
            out.append(PdfOutlineItem(title=title[:160], page=page_num, level=level))


def inspect_pdf(pdf_path: Path) -> PdfMetadata:
    """Inspect a local PDF file for page count, title/author, aspect ratio, and chapter TOC."""
    renderer_ok = has_pdf_renderer()
    try:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        title = ""
        author = ""
        meta = reader.metadata
        if meta is not None:
            title = str(getattr(meta, "title", "") or "").strip()
            author = str(getattr(meta, "author", "") or "").strip()

        aspect = 0.7727
        if total_pages > 0:
            with contextlib.suppress(Exception):
                box = reader.pages[0].mediabox
                w = float(box.width)
                h = float(box.height)
                if w > 0 and h > 0:
                    aspect = max(0.45, min(1.8, round(w / h, 4)))

        outline_items: list[PdfOutlineItem] = []
        with contextlib.suppress(Exception):
            raw_outline = reader.outline
            if raw_outline:
                _extract_outline_recursive(reader, raw_outline, level=0, out=outline_items)

        return PdfMetadata(
            total_pages=total_pages,
            title=title,
            author=author,
            page_aspect_ratio=aspect,
            outline=outline_items,
            has_renderer=renderer_ok,
        )
    except Exception as exc:
        logger.warning("PDF inspection failed for %s (%s)", pdf_path.name, type(exc).__name__)
        return PdfMetadata(total_pages=0, has_renderer=renderer_ok)


def _looks_like_heading(line: str, *, outline_titles: set[str]) -> int:
    """Return Markdown heading level (2 or 3) if `line` looks like a heading, else 0."""
    s = line.strip()
    if not s or len(s) > 105 or len(s) < 3:
        return 0
    if _BULLET_LINE_RE.match(s) or _BARE_PAGE_NUM_RE.match(s):
        return 0
    norm = _WS_RE.sub(" ", s).lower()
    if norm in outline_titles:
        return 2
    if _CHAPTER_HEADING_RE.match(s) and not s.endswith((".", ",", ";")):
        return 2 if re.match(r"^(?:chapter|part|appendix)\b", s, re.IGNORECASE) else 3
    words = s.split()
    if (
        2 <= len(words) <= 10
        and s.isupper()
        and any(c.isalpha() for c in s)
        and not s.endswith((".", ",", ";"))
    ):
        return 2
    return 0


def _reflow_page_to_markdown(
    raw_text: str,
    *,
    repeated_edges: set[str],
    outline_titles: set[str],
    page_num: int,
    file_id: str,
    has_renderer: bool,
) -> PdfPageMarkdown:
    """Convert raw pypdf page text into clean, readable Markdown paragraphs and headings."""
    raw_lines = [ln.strip() for ln in (raw_text or "").replace("\r\n", "\n").splitlines()]

    # Strip repeated running headers/footers and bare page numbers at top/bottom of page
    while raw_lines and (
        not raw_lines[0]
        or _BARE_PAGE_NUM_RE.match(raw_lines[0])
        or _WS_RE.sub(" ", raw_lines[0]).lower() in repeated_edges
    ):
        raw_lines.pop(0)
    while raw_lines and (
        not raw_lines[-1]
        or _BARE_PAGE_NUM_RE.match(raw_lines[-1])
        or _WS_RE.sub(" ", raw_lines[-1]).lower() in repeated_edges
    ):
        raw_lines.pop()

    # Handle scanned / diagram / cover-image pages cleanly by embedding the rendered page image
    joined_plain = " ".join(ln for ln in raw_lines if ln).strip()
    if len(joined_plain) < 18:
        if has_renderer:
            img_md = f"![Page {page_num}](/api/files/{file_id}/pdf/pages/{page_num}/render?dpi=144)"
            if joined_plain:
                img_md = f"{img_md}\n\n*{joined_plain}*"
            return PdfPageMarkdown(
                page=page_num,
                markdown=img_md,
                word_count=len(joined_plain.split()),
                is_image_page=True,
            )
        return PdfPageMarkdown(
            page=page_num,
            markdown=joined_plain or f"*Page {page_num}*",
            word_count=len(joined_plain.split()),
            is_image_page=True,
        )

    blocks: list[str] = []
    para_buf: list[str] = []

    def _flush_para() -> None:
        if not para_buf:
            return
        merged = ""
        for seg in para_buf:
            if not merged:
                merged = seg
            elif (
                merged.endswith("-")
                and len(merged) > 2
                and merged[-2].isalpha()
                and seg[:1].islower()
            ):
                merged = merged[:-1] + seg
            else:
                merged = f"{merged} {seg}"
        blocks.append(merged.strip())
        para_buf.clear()

    for line in raw_lines:
        if not line:
            _flush_para()
            continue

        h_lvl = _looks_like_heading(line, outline_titles=outline_titles)
        if h_lvl:
            _flush_para()
            prefix = "#" * h_lvl
            clean_h = line.title() if (line.isupper() and len(line) > 5) else line
            blocks.append(f"{prefix} {clean_h}")
            continue

        if _BULLET_LINE_RE.match(line):
            _flush_para()
            normalized_bullet = re.sub(r"^[•◦▪▫‣●○–—]\s+", "- ", line)
            blocks.append(normalized_bullet)
            continue

        # Detect likely paragraph break when previous line ended a sentence and was short
        if (
            para_buf
            and len(para_buf[-1]) < 58
            and para_buf[-1].endswith((".", "!", "?", '."', '?"', '!"'))
            and line[:1].isupper()
        ):
            _flush_para()

        para_buf.append(line)

    _flush_para()

    # Merge consecutive bullet items without extra blank lines between them
    out_parts: list[str] = []
    for blk in blocks:
        is_bullet = bool(re.match(r"^(?:[-*]|\d+[.)])\s+", blk))
        prev_bullet = bool(
            out_parts and re.match(r"^(?:[-*]|\d+[.)])\s+", out_parts[-1].splitlines()[-1])
        )
        if is_bullet and prev_bullet:
            out_parts[-1] = f"{out_parts[-1]}\n{blk}"
        else:
            out_parts.append(blk)

    md = "\n\n".join(out_parts).strip()
    return PdfPageMarkdown(
        page=page_num,
        markdown=md,
        word_count=len(md.split()),
        is_image_page=False,
    )


def extract_pdf_pages_markdown(
    pdf_path: Path,
    *,
    file_id: str,
    cache_dir: Path,
    outline: Sequence[PdfOutlineItem] = (),
    has_renderer: bool = False,
) -> list[PdfPageMarkdown]:
    """Extract clean, reflowed Markdown per 1-based page with mtime-keyed JSON disk cache."""
    safe_id = _safe_file_id(file_id)
    file_cache = (cache_dir.expanduser().resolve() / safe_id).resolve()
    pdf_mtime = pdf_path.stat().st_mtime_ns
    cache_file = file_cache / "extracted_pages_v1.json"

    if cache_file.exists():
        with contextlib.suppress(Exception):
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("mtime_ns") == pdf_mtime
                and cached.get("has_renderer") == has_renderer
                and isinstance(cached.get("pages"), list)
            ):
                return [
                    PdfPageMarkdown(
                        page=int(p["page"]),
                        markdown=str(p["markdown"]),
                        word_count=int(p.get("word_count", 0)),
                        is_image_page=bool(p.get("is_image_page", False)),
                    )
                    for p in cached["pages"]
                ]

    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    if total == 0:
        return []

    raw_texts: list[str] = []
    edge_counts: Counter[str] = Counter()
    for pg in reader.pages:
        try:
            txt = pg.extract_text() or ""
        except Exception:
            txt = ""
        raw_texts.append(txt)
        non_empty = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if non_empty:
            first_norm = _WS_RE.sub(" ", non_empty[0]).lower()
            if len(first_norm) <= 90:
                edge_counts[first_norm] += 1
            if len(non_empty) > 1:
                last_norm = _WS_RE.sub(" ", non_empty[-1]).lower()
                if len(last_norm) <= 90:
                    edge_counts[last_norm] += 1

    # Running headers/footers repeat on >= 35% of pages in multi-page PDFs (at least 3 pages)
    threshold = max(3, int(total * 0.35))
    repeated_edges = {k for k, cnt in edge_counts.items() if total >= 4 and cnt >= threshold}
    outline_titles = {_WS_RE.sub(" ", o.title).lower() for o in outline if o.title.strip()}

    pages: list[PdfPageMarkdown] = []
    for idx, txt in enumerate(raw_texts, 1):
        pages.append(
            _reflow_page_to_markdown(
                txt,
                repeated_edges=repeated_edges,
                outline_titles=outline_titles,
                page_num=idx,
                file_id=file_id,
                has_renderer=has_renderer,
            )
        )

    # Persist cleanly to disk cache so subsequent opens are instant
    with contextlib.suppress(Exception):
        if cache_dir.expanduser().resolve() in file_cache.parents:
            file_cache.mkdir(parents=True, exist_ok=True)
            payload = {
                "mtime_ns": pdf_mtime,
                "has_renderer": has_renderer,
                "pages": [
                    {
                        "page": p.page,
                        "markdown": p.markdown,
                        "word_count": p.word_count,
                        "is_image_page": p.is_image_page,
                    }
                    for p in pages
                ],
            }
            tmp_path = file_cache / f".tmp_md_{uuid.uuid4().hex[:8]}.json"
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, cache_file)

    return pages


def extract_pdf_page_text(pdf_path: Path, page: int) -> tuple[str, int]:
    """Extract clean text from a 1-based PDF page; returns `(text, total_pages)`."""
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    if total_pages == 0 or page < 1 or page > total_pages:
        raise ValueError(f"Page {page} out of range (1..{total_pages})")
    raw = reader.pages[page - 1].extract_text() or ""
    lines = [ln.rstrip() for ln in raw.splitlines()]
    cleaned = "\n".join(lines).strip()
    return cleaned, total_pages


def search_pdf_pages(
    pdf_path: Path,
    query: str,
    *,
    max_hits: int = 60,
) -> list[PdfSearchMatch]:
    """Search across all pages of a local PDF and return page-numbered context snippets."""
    needle = query.strip()
    if not needle:
        return []
    needle_lower = needle.lower()
    reader = PdfReader(str(pdf_path))
    matches: list[PdfSearchMatch] = []

    for idx, pg in enumerate(reader.pages, 1):
        if len(matches) >= max_hits:
            break
        try:
            text = _WS_RE.sub(" ", pg.extract_text() or "").strip()
        except Exception:
            continue
        if not text:
            continue
        lower = text.lower()
        pos = lower.find(needle_lower)
        if pos == -1:
            continue
        count = lower.count(needle_lower)
        start = max(0, pos - 64)
        end = min(len(text), pos + len(needle) + 92)
        snippet = text[start:end].strip()
        if start > 0:
            snippet = "…" + snippet
        if end < len(text):
            snippet = snippet + "…"
        matches.append(PdfSearchMatch(page=idx, snippet=snippet, count=count))

    return matches


def render_pdf_page(
    pdf_path: Path,
    cache_dir: Path,
    file_id: str,
    page: int,
    *,
    dpi: int = 144,
) -> Path:
    """Render a 1-based PDF page to a cached PNG via Poppler `pdftoppm`."""
    pdftoppm_bin = shutil.which("pdftoppm")
    if not pdftoppm_bin:
        raise RuntimeError("Local PDF page renderer (pdftoppm) is not installed.")
    if page < 1:
        raise ValueError("Page number must be >= 1")

    safe_id = _safe_file_id(file_id)
    snapped_dpi = _snap_dpi(dpi)
    file_cache = (cache_dir.expanduser().resolve() / safe_id).resolve()
    if cache_dir.expanduser().resolve() not in file_cache.parents:
        raise PermissionError("Invalid PDF cache path")
    file_cache.mkdir(parents=True, exist_ok=True)

    target = file_cache / f"p{page}_d{snapped_dpi}.png"
    pdf_mtime = pdf_path.stat().st_mtime_ns
    if target.exists() and target.stat().st_size > 0 and target.stat().st_mtime_ns >= pdf_mtime:
        return target

    tmp_prefix = file_cache / f".tmp_{page}_{snapped_dpi}_{uuid.uuid4().hex[:8]}"
    tmp_png = Path(f"{tmp_prefix}.png")
    try:
        subprocess.run(
            [
                pdftoppm_bin,
                "-png",
                "-r",
                str(snapped_dpi),
                "-f",
                str(page),
                "-l",
                str(page),
                "-singlefile",
                str(pdf_path),
                str(tmp_prefix),
            ],
            check=True,
            capture_output=True,
            timeout=25,
        )
        if not tmp_png.exists() or tmp_png.stat().st_size == 0:
            raise ValueError(f"Page {page} could not be rendered (out of range or empty)")
        os.replace(tmp_png, target)
        return target
    except subprocess.CalledProcessError as exc:
        err_msg = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise ValueError(f"PDF render failed on page {page}: {err_msg[:200]}") from exc
    finally:
        with contextlib.suppress(OSError):
            if tmp_png.exists():
                tmp_png.unlink()


def clear_pdf_render_cache(cache_dir: Path, file_id: str) -> None:
    """Remove all cached page PNGs for a deleted PDF file."""
    with contextlib.suppress(Exception):
        safe_id = _safe_file_id(file_id)
        file_cache = (cache_dir.expanduser().resolve() / safe_id).resolve()
        if cache_dir.expanduser().resolve() in file_cache.parents and file_cache.exists():
            shutil.rmtree(file_cache, ignore_errors=True)


def export_study_markdown(
    *,
    title: str,
    filename: str,
    state: PdfReadingState,
    bookmarks: Sequence[PdfBookmark],
    notes: Sequence[PdfNote],
) -> str:
    """Render a book's reading progress, bookmarks, and notes into a polished Markdown document."""
    clean_title = title.strip() or filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
    pct = (
        round((state.last_page / state.total_pages) * 100)
        if state.total_pages > 0 and state.last_page > 0
        else 0
    )
    mins = max(0, state.reading_seconds // 60)
    lines: list[str] = [
        "---",
        f'title: "{clean_title} — Study Notes"',
        f'source_pdf: "{filename}"',
        f'progress: "Page {state.last_page} of {state.total_pages or "?"} ({pct}%)"',
        "tags: [pdf-notes, book-study]",
        "---",
        "",
        f"# {clean_title} — Study Notes",
        "",
        f"> **Source PDF:** `{filename}` · **Last Read:** Page {state.last_page}"
        + (f" of {state.total_pages} ({pct}%)" if state.total_pages else "")
        + (f" · **Reading Time:** {mins} min" if mins else ""),
        "",
    ]

    if bookmarks:
        lines.append("## Bookmarks")
        lines.append("")
        for bm in sorted(bookmarks, key=lambda b: (b.page, b.created_at)):
            lbl = bm.label.strip() or f"Page {bm.page}"
            lines.append(f"- **Page {bm.page}** (`{bm.color}`) — {lbl}")
        lines.append("")

    if notes:
        lines.append("## Notes & Highlights")
        lines.append("")
        # Group book-wide notes (page == 0) first, then page-ordered notes
        ordered = sorted(notes, key=lambda n: (n.page, -int(n.pinned), n.created_at))
        current_page: int | None = None
        for note in ordered:
            if note.page != current_page:
                current_page = note.page
                heading = "General Book Notes" if current_page == 0 else f"Page {current_page}"
                lines.append(f"### {heading}")
                lines.append("")
            if note.title.strip() == "__nb_markdown__":
                if note.content.strip():
                    lines.append(note.content.strip())
                    lines.append("")
                continue
            pin_tag = " 📌" if note.pinned else ""
            kind_badge = f"`{note.kind}`"
            if note.title.strip():
                lines.append(f"#### {note.title.strip()}{pin_tag} {kind_badge}")
            else:
                lines.append(f"- {kind_badge}{pin_tag}")
            if note.quote.strip():
                for qline in note.quote.strip().splitlines():
                    lines.append(f"> {qline}")
                lines.append("")
            if note.content.strip():
                lines.append(note.content.strip())
                lines.append("")
    else:
        lines.append("_No study notes recorded yet._")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


class PdfStudyStore:
    """Async SQLite repository for PDF reading progress, bookmarks, and page-linked notes."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _row_to_state(row: Any) -> PdfReadingState:
        return PdfReadingState(
            file_id=str(row["file_id"]),
            last_page=int(row["last_page"]),
            total_pages=int(row["total_pages"]),
            scroll_ratio=float(row["scroll_ratio"]),
            zoom=float(row["zoom"]),
            theme=str(row["theme"]),  # type: ignore[arg-type]
            paper_tone=str(row["paper_tone"]),  # type: ignore[arg-type]
            notebook_paper=str(row["notebook_paper"]),  # type: ignore[arg-type]
            cover_solo=bool(row["cover_solo"]),
            reading_seconds=int(row["reading_seconds"]),
            updated_at=int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_bookmark(row: Any) -> PdfBookmark:
        return PdfBookmark(
            id=str(row["id"]),
            file_id=str(row["file_id"]),
            page=int(row["page"]),
            label=str(row["label"] or ""),
            color=str(row["color"] or "amber"),  # type: ignore[arg-type]
            created_at=int(row["created_at"]),
        )

    @staticmethod
    def _row_to_note(row: Any) -> PdfNote:
        return PdfNote(
            id=str(row["id"]),
            file_id=str(row["file_id"]),
            page=int(row["page"]),
            title=str(row["title"] or ""),
            content=str(row["content"] or ""),
            quote=str(row["quote"] or ""),
            color=str(row["color"] or "amber"),  # type: ignore[arg-type]
            kind=str(row["kind"] or "note"),  # type: ignore[arg-type]
            pinned=bool(row["pinned"]),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
        )

    async def get_state(self, file_id: str) -> PdfReadingState:
        cur = await self._db.conn.execute(
            "SELECT * FROM pdf_reading_state WHERE file_id = ?",
            (file_id,),
        )
        row = await cur.fetchone()
        if row is None:
            return PdfReadingState(file_id=file_id)
        return self._row_to_state(row)

    async def list_all_states(self) -> dict[str, PdfReadingState]:
        cur = await self._db.conn.execute("SELECT * FROM pdf_reading_state")
        rows = await cur.fetchall()
        return {str(r["file_id"]): self._row_to_state(r) for r in rows}

    async def upsert_state(
        self,
        file_id: str,
        *,
        last_page: int | None = None,
        total_pages: int | None = None,
        scroll_ratio: float | None = None,
        zoom: float | None = None,
        theme: PdfLayoutTheme | None = None,
        paper_tone: PdfPaperTone | None = None,
        notebook_paper: PdfNotebookPaper | None = None,
        cover_solo: bool | None = None,
        reading_seconds_delta: int = 0,
    ) -> PdfReadingState:
        current = await self.get_state(file_id)
        now = int(time.time() * 1000)
        next_total = (
            total_pages if (total_pages is not None and total_pages >= 0) else current.total_pages
        )
        raw_page = last_page if last_page is not None else current.last_page
        next_page = max(1, min(raw_page, next_total)) if next_total > 0 else max(1, raw_page)

        next_theme = current.theme
        if theme is not None:
            clean_theme = theme.strip().lower()
            if _THEME_SLUG_RE.match(clean_theme):
                next_theme = clean_theme

        updated = PdfReadingState(
            file_id=file_id,
            last_page=next_page,
            total_pages=next_total,
            scroll_ratio=max(
                0.0, min(1.0, scroll_ratio if scroll_ratio is not None else current.scroll_ratio)
            ),
            zoom=max(0.5, min(2.5, zoom if zoom is not None else current.zoom)),
            theme=next_theme,
            paper_tone=paper_tone if paper_tone is not None else current.paper_tone,
            notebook_paper=notebook_paper if notebook_paper is not None else current.notebook_paper,
            cover_solo=cover_solo if cover_solo is not None else current.cover_solo,
            reading_seconds=max(0, current.reading_seconds + max(0, int(reading_seconds_delta))),
            updated_at=now,
        )
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO pdf_reading_state (
                    file_id, last_page, total_pages, scroll_ratio, zoom,
                    theme, paper_tone, notebook_paper, cover_solo, reading_seconds, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    last_page = excluded.last_page,
                    total_pages = excluded.total_pages,
                    scroll_ratio = excluded.scroll_ratio,
                    zoom = excluded.zoom,
                    theme = excluded.theme,
                    paper_tone = excluded.paper_tone,
                    notebook_paper = excluded.notebook_paper,
                    cover_solo = excluded.cover_solo,
                    reading_seconds = excluded.reading_seconds,
                    updated_at = excluded.updated_at
                """,
                (
                    updated.file_id,
                    updated.last_page,
                    updated.total_pages,
                    updated.scroll_ratio,
                    updated.zoom,
                    updated.theme,
                    updated.paper_tone,
                    updated.notebook_paper,
                    1 if updated.cover_solo else 0,
                    updated.reading_seconds,
                    updated.updated_at,
                ),
            )
            await self._db.conn.commit()
        return updated

    async def list_bookmarks(self, file_id: str) -> list[PdfBookmark]:
        cur = await self._db.conn.execute(
            "SELECT * FROM pdf_bookmarks WHERE file_id = ? ORDER BY page ASC, created_at ASC",
            (file_id,),
        )
        return [self._row_to_bookmark(r) for r in await cur.fetchall()]

    async def add_bookmark(
        self,
        file_id: str,
        *,
        page: int,
        label: str = "",
        color: PdfAccentColor = "amber",
    ) -> PdfBookmark:
        now = int(time.time() * 1000)
        bm = PdfBookmark(
            id=f"bm_{uuid.uuid4().hex[:12]}",
            file_id=file_id,
            page=max(1, int(page)),
            label=label.strip()[:160],
            color=color,
            created_at=now,
        )
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO pdf_bookmarks (id, file_id, page, label, color, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (bm.id, bm.file_id, bm.page, bm.label, bm.color, bm.created_at),
            )
            await self._db.conn.commit()
        return bm

    async def delete_bookmark(self, file_id: str, bookmark_id: str) -> bool:
        async with self._db.write_lock:
            cur = await self._db.conn.execute(
                "DELETE FROM pdf_bookmarks WHERE file_id = ? AND id = ?",
                (file_id, bookmark_id),
            )
            await self._db.conn.commit()
            return (cur.rowcount or 0) > 0

    async def list_notes(self, file_id: str) -> list[PdfNote]:
        cur = await self._db.conn.execute(
            """
            SELECT * FROM pdf_notes
            WHERE file_id = ?
            ORDER BY pinned DESC, page ASC, updated_at DESC
            """,
            (file_id,),
        )
        return [self._row_to_note(r) for r in await cur.fetchall()]

    async def create_note(
        self,
        file_id: str,
        *,
        page: int = 0,
        title: str = "",
        content: str = "",
        quote: str = "",
        color: PdfAccentColor = "amber",
        kind: PdfNoteKind = "note",
        pinned: bool = False,
    ) -> PdfNote:
        now = int(time.time() * 1000)
        note = PdfNote(
            id=f"note_{uuid.uuid4().hex[:12]}",
            file_id=file_id,
            page=max(0, int(page)),
            title=title.strip()[:160],
            content=content.strip()[:20_000],
            quote=quote.strip()[:4_000],
            color=color,
            kind=kind,
            pinned=bool(pinned),
            created_at=now,
            updated_at=now,
        )
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO pdf_notes (
                    id, file_id, page, title, content, quote, color, kind, pinned,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    note.id,
                    note.file_id,
                    note.page,
                    note.title,
                    note.content,
                    note.quote,
                    note.color,
                    note.kind,
                    1 if note.pinned else 0,
                    note.created_at,
                    note.updated_at,
                ),
            )
            await self._db.conn.commit()
        return note

    async def update_note(
        self,
        file_id: str,
        note_id: str,
        *,
        page: int | None = None,
        title: str | None = None,
        content: str | None = None,
        quote: str | None = None,
        color: PdfAccentColor | None = None,
        kind: PdfNoteKind | None = None,
        pinned: bool | None = None,
    ) -> PdfNote | None:
        cur = await self._db.conn.execute(
            "SELECT * FROM pdf_notes WHERE file_id = ? AND id = ?",
            (file_id, note_id),
        )
        row = await cur.fetchone()
        if row is None:
            return None
        existing = self._row_to_note(row)
        now = int(time.time() * 1000)
        updated = PdfNote(
            id=existing.id,
            file_id=existing.file_id,
            page=max(0, int(page)) if page is not None else existing.page,
            title=title.strip()[:160] if title is not None else existing.title,
            content=content.strip()[:20_000] if content is not None else existing.content,
            quote=quote.strip()[:4_000] if quote is not None else existing.quote,
            color=color if color is not None else existing.color,
            kind=kind if kind is not None else existing.kind,
            pinned=bool(pinned) if pinned is not None else existing.pinned,
            created_at=existing.created_at,
            updated_at=now,
        )
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                UPDATE pdf_notes
                SET page = ?, title = ?, content = ?, quote = ?, color = ?,
                    kind = ?, pinned = ?, updated_at = ?
                WHERE file_id = ? AND id = ?
                """,
                (
                    updated.page,
                    updated.title,
                    updated.content,
                    updated.quote,
                    updated.color,
                    updated.kind,
                    1 if updated.pinned else 0,
                    updated.updated_at,
                    file_id,
                    note_id,
                ),
            )
            await self._db.conn.commit()
        return updated

    async def delete_note(self, file_id: str, note_id: str) -> bool:
        async with self._db.write_lock:
            cur = await self._db.conn.execute(
                "DELETE FROM pdf_notes WHERE file_id = ? AND id = ?",
                (file_id, note_id),
            )
            await self._db.conn.commit()
            return (cur.rowcount or 0) > 0
