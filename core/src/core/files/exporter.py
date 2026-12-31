"""Refined per-format document exporter (DOCX, XLSX, PPTX, PDF, MD, CSV, JSON, TXT).

Features:
- Recursive JSON auto-fixer (`find_table_data`, `extract_sheets_data`) that recovers clean
  single- or multi-sheet tables from messy LLM JSON structures AND Markdown tables.
- Publication-grade styling tailored to each file format (Word tables & callouts, Excel
  formulas/number formats/AutoFilter/frozen headers, 16:9 PowerPoint decks with cover + notes,
  ReportLab PDFs with auto-wrapped tables & running page footers, UTF-8 BOM CSV, structured JSON).
"""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from xml.sax.saxutils import escape as xml_escape

from core.files.storage import sanitize_filename
from core.files.template_style import (
    ParsedMarkdownDoc,
    TemplateExportProfile,
    get_reportlab_font_quad,
    parse_document_frontmatter,
    render_ornament_for_reportlab,
    resolve_template_profile,
)
from core.templates.registry import MarkdownTemplateSpec

ExportFormat = Literal["docx", "xlsx", "pptx", "pdf", "md", "csv", "json", "txt"]

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_INLINE_MD_RE = re.compile(
    r"(\*\*[^*]+\*\*|==[^=\n]+==|`[^`]+`|\[[^\]\n]+\]\([^)\n]+\)|\*[^*\n]+\*)"
)
_TASK_ITEM_RE = re.compile(r"^[-*•+]\s+\[([ xX])\]\s+(.*)$")
_CALLOUT_HEADER_RE = re.compile(r"^\[!([A-Za-z]+)\]\s*(.*)$")
_ALREADY_NUMBERED_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+")
_CURRENCY_RE = re.compile(r"^\$\s*(-?[\d,]+(?:\.\d+)?)$")
_PERCENT_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*%$")
_INT_RE = re.compile(r"^-?\d{1,12}$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+$")
_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _xml_safe(value: object) -> str:
    """Strip control characters illegal in XML/OOXML (DOCX/XLSX/PPTX) and ReportLab."""
    return _ILLEGAL_XML_RE.sub("", str(value if value is not None else ""))


@dataclass(frozen=True)
class ExportedDocument:
    """In-memory generated document ready to persist into FileStore."""

    filename: str
    mime_type: str
    file_format: ExportFormat
    content_bytes: bytes
    summary: str
    extracted_text: str = ""


def _safe_stem(name: str, fallback: str = "document") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_-")
    return cleaned[:72] or fallback


def _ensure_ext(filename: str, ext: str, fallback_stem: str) -> str:
    raw = (filename or "").strip()
    if not raw:
        raw = f"{_safe_stem(fallback_stem)}.{ext}"
    if not raw.lower().endswith(f".{ext}"):
        raw = f"{raw}.{ext}"
    return sanitize_filename(raw, fallback=f"{fallback_stem}.{ext}")


# ---------------------------------------------------------------------------
# Auto-Fix Table & Slide Parsers (inspired by Document Generator v3.3 + upgrades)
# ---------------------------------------------------------------------------


def find_table_data(data: Any) -> list[list[Any]]:
    """Recursively recover a 2D table `[[header...], [row...]]` from arbitrary JSON structures."""
    if isinstance(data, list):
        if not data:
            return []
        first = data[0]
        if isinstance(first, list):
            return [list(r) if isinstance(r, (list, tuple)) else [r] for r in data]
        if isinstance(first, dict):
            for key in ("data", "rows", "cells", "values"):
                if key in first and isinstance(first[key], list):
                    nested = find_table_data(first[key])
                    if nested:
                        return nested
            # List of objects -> union headers preserving insertion order
            headers: list[str] = []
            for item in data:
                if isinstance(item, dict):
                    for k in item:
                        ks = str(k)
                        if ks not in headers:
                            headers.append(ks)
            rows: list[list[Any]] = [headers]
            for item in data:
                if isinstance(item, dict):
                    rows.append([item.get(h, "") for h in headers])
            return rows
        return [["Value"], *[[item] for item in data]]

    if isinstance(data, dict):
        for key in ("sheets", "tables", "data", "rows", "result", "content"):
            if key in data:
                res = find_table_data(data[key])
                if res and isinstance(res[0], list):
                    return res
        for val in data.values():
            if isinstance(val, (list, dict)):
                res = find_table_data(val)
                if res and isinstance(res[0], list):
                    return res
        # Flat key-value object -> 2-column table
        if data:
            return [["Field", "Value"], *[[str(k), v] for k, v in data.items()]]

    return []


def extract_markdown_tables(markdown: str) -> list[tuple[str, list[list[str]]]]:
    """Extract all Markdown pipe tables along with their nearest preceding heading."""
    lines = markdown.splitlines()
    tables: list[tuple[str, list[list[str]]]] = []
    last_heading = ""
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("#"):
            last_heading = stripped.lstrip("#").strip()[:30]
            i += 1
            continue
        if "|" in stripped and i + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
            rows: list[list[str]] = []
            header = [c.strip() for c in stripped.strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < len(lines) and "|" in lines[i].strip() and lines[i].strip():
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row_cells)
                i += 1
            sheet_name = last_heading or f"Table {len(tables) + 1}"
            tables.append((sheet_name, rows))
            continue
        i += 1
    return tables


def _clean_sheet_title(name: str, existing: set[str], idx: int) -> str:
    clean = re.sub(r"[\\/*?:\[\]]+", " ", (name or "").strip())
    clean = " ".join(clean.split())[:31] or f"Sheet{idx}"
    base = clean
    n = 2
    while clean.lower() in existing:
        suffix = f" {n}"
        clean = f"{base[: 31 - len(suffix)]}{suffix}"
        n += 1
    existing.add(clean.lower())
    return clean


def extract_sheets_data(
    raw_input: str, *, default_sheet: str = "Sheet1"
) -> list[tuple[str, list[list[Any]]]]:
    """Extract one or more named sheets from JSON, fenced JSON, Markdown tables, or CSV/prose."""
    text = (raw_input or "").strip()
    if not text:
        return []

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_FENCE_RE.search(text)
        if m:
            try:
                parsed = json.loads(m.group(1).strip())
            except json.JSONDecodeError:
                parsed = None

    used_names: set[str] = set()
    sheets: list[tuple[str, list[list[Any]]]] = []

    if parsed is not None:
        # Case A: {"sheets": [{"name": "...", "data": [[...]]}, ...]}
        if (
            isinstance(parsed, dict)
            and isinstance(parsed.get("sheets"), list)
            and parsed["sheets"]
            and isinstance(parsed["sheets"][0], dict)
        ):
            for idx, item in enumerate(parsed["sheets"], 1):
                if not isinstance(item, dict):
                    continue
                sname = _clean_sheet_title(
                    str(item.get("name") or item.get("title") or f"Sheet{idx}"), used_names, idx
                )
                tbl = find_table_data(item.get("data") or item.get("rows") or item)
                if tbl:
                    sheets.append((sname, tbl))
            if sheets:
                return sheets

        # Case B: {"Sheet1": [[...]], "Sheet2": [{"a": 1}]}
        if (
            isinstance(parsed, dict)
            and all(isinstance(v, (list, dict)) for v in parsed.values())
            and len(parsed) >= 2
            and not any(k in parsed for k in ("data", "rows", "tables", "result"))
        ):
            for idx, (k, v) in enumerate(parsed.items(), 1):
                tbl = find_table_data(v)
                if tbl:
                    sname = _clean_sheet_title(str(k), used_names, idx)
                    sheets.append((sname, tbl))
            if sheets:
                return sheets

        tbl = find_table_data(parsed)
        if tbl:
            return [(_clean_sheet_title(default_sheet, used_names, 1), tbl)]

    # Case C: Markdown pipe tables inside prose
    md_tables = extract_markdown_tables(text)
    if md_tables:
        for idx, (name, rows) in enumerate(md_tables, 1):
            sheets.append((_clean_sheet_title(name, used_names, idx), rows))
        return sheets

    # Case D: CSV-like text (2+ lines with consistent commas)
    non_empty = [ln for ln in text.splitlines() if ln.strip()]
    if len(non_empty) >= 2 and non_empty[0].count(",") >= 1:
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            return [(_clean_sheet_title(default_sheet, used_names, 1), rows)]

    # Case E: Structured prose fallback -> Section / Content rows so 1-click export never fails
    sections = _parse_markdown_sections(text)
    if sections:
        rows_out: list[list[Any]] = [["Section", "Content"]]
        for heading, body in sections:
            rows_out.append([heading, body])
        return [(_clean_sheet_title(default_sheet, used_names, 1), rows_out)]

    return []


def parse_slides_from_text(text: str) -> list[dict[str, Any]]:
    """Parse slides from JSON array, `Slide N:` sections, or Markdown `##` headings."""
    raw = (text or "").strip()
    if not raw:
        return []

    # 1. Try JSON array (or fenced JSON)
    candidates = [raw]
    m = _JSON_FENCE_RE.search(raw)
    if m:
        candidates.append(m.group(1).strip())
    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict) and isinstance(data.get("slides"), list):
                data = data["slides"]
            if isinstance(data, list) and data and isinstance(data[0], dict):
                out: list[dict[str, Any]] = []
                for idx, item in enumerate(data, 1):
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or item.get("heading") or f"Slide {idx}").strip()
                    bullets = item.get("bullets")
                    if isinstance(bullets, list):
                        content = "\n".join(
                            f"- {str(b).strip()}" for b in bullets if str(b).strip()
                        )
                    else:
                        content = str(item.get("content") or item.get("body") or "").strip()
                    notes = str(item.get("notes") or item.get("speaker_notes") or "").strip()
                    out.append({"title": title, "content": content, "notes": notes})
                if out:
                    return out
        except json.JSONDecodeError:
            continue

    # 2. Plain text / Markdown splitting on `Slide N:` or `#/##/###` headers
    segments = re.split(r"(?:^|\n)(?:Slide\s*\d+\s*[:.\-]*\s*|#{1,3}\s+)", raw, flags=re.IGNORECASE)
    slides: list[dict[str, Any]] = []
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        lines = [ln.rstrip() for ln in seg.splitlines()]
        first = lines[0].strip(" :#-*")
        rest = "\n".join(lines[1:]).strip()
        if first or rest:
            slides.append(
                {"title": first or f"Slide {len(slides) + 1}", "content": rest, "notes": ""}
            )

    # 3. Single unstructured prose fallback -> chunk cleanly into slides
    if not slides and raw:
        paras = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        for i in range(0, len(paras), 3):
            chunk = "\n".join(f"- {p[:220]}" for p in paras[i : i + 3])
            slides.append({"title": f"Key Points ({i // 3 + 1})", "content": chunk, "notes": ""})

    return slides


def _parse_markdown_sections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    cur_heading = "Overview"
    buf: list[str] = []
    for line in markdown.splitlines():
        st = line.strip()
        if st.startswith("#"):
            if buf:
                sections.append((cur_heading, "\n".join(buf).strip()))
                buf = []
            cur_heading = st.lstrip("#").strip() or "Section"
        else:
            buf.append(line)
    if buf or not sections:
        body = "\n".join(buf).strip()
        if body:
            sections.append((cur_heading, body))
    return sections


def _parse_markdown_blocks(markdown: str) -> list[dict[str, Any]]:
    """Parse Markdown into structured blocks (heading, list, table, code, quote, paragraph)."""
    lines = markdown.splitlines()
    blocks: list[dict[str, Any]] = []
    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()
        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(code_lines)})
            continue

        # Horizontal rule (preserved so templates can render ornamental dividers!)
        if re.match(r"^[-*_]{3,}$", stripped):
            blocks.append({"type": "hr"})
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = min(len(hm.group(1)), 4)
            blocks.append({"type": "heading", "level": lvl, "text": hm.group(2).strip()})
            i += 1
            continue

        # Markdown table
        if "|" in stripped and i + 1 < len(lines) and _MD_TABLE_SEP_RE.match(lines[i + 1].strip()):
            rows: list[list[str]] = [[c.strip() for c in stripped.strip("|").split("|")]]
            i += 2
            while i < len(lines) and "|" in lines[i].strip() and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            blocks.append({"type": "table", "rows": rows})
            continue

        # Blockquote / Obsidian-GitHub Callout
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            first_q = q_lines[0] if q_lines else ""
            cm = _CALLOUT_HEADER_RE.match(first_q)
            if cm:
                kind = cm.group(1).upper()
                ctitle = cm.group(2).strip() or kind.title()
                body_txt = " ".join(ln for ln in q_lines[1:] if ln).strip()
                blocks.append({"type": "callout", "kind": kind, "title": ctitle, "text": body_txt})
            else:
                blocks.append({"type": "quote", "text": " ".join(q_lines)})
            continue

        # Task checkbox item
        tm = _TASK_ITEM_RE.match(stripped)
        if tm:
            blocks.append(
                {"type": "task", "checked": tm.group(1).lower() == "x", "text": tm.group(2).strip()}
            )
            i += 1
            continue

        # Bullet item
        bm = re.match(r"^[-*•+]\s+(.*)$", stripped)
        if bm:
            blocks.append({"type": "bullet", "text": bm.group(1).strip()})
            i += 1
            continue

        # Numbered list item
        nm = re.match(r"^(\d+)[.)]\s+(.*)$", stripped)
        if nm:
            blocks.append({"type": "numbered", "num": nm.group(1), "text": nm.group(2).strip()})
            i += 1
            continue

        # Normal paragraph (coalesce consecutive plain lines)
        p_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "```", ">"))
                or re.match(r"^[-*•+]\s+", nxt)
                or re.match(r"^\d+[.)]\s+", nxt)
                or re.match(r"^[-*_]{3,}$", nxt)
                or (
                    "|" in nxt
                    and i + 1 < len(lines)
                    and _MD_TABLE_SEP_RE.match(lines[i + 1].strip())
                )
            ):
                break
            p_lines.append(nxt)
            i += 1
        blocks.append({"type": "paragraph", "text": " ".join(p_lines)})
    return blocks


class _SectionCounter:
    """Tracks hierarchical CSS-style section numbers (matches spike.html counter behavior)."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.h1 = 0
        self.h2 = 0
        self.h3 = 0

    def format_heading(self, level: int, text: str) -> str:
        clean = text.strip()
        if not self.enabled or _ALREADY_NUMBERED_RE.match(clean):
            return clean
        if level == 1:
            self.h1 += 1
            self.h2 = 0
            self.h3 = 0
            return f"{self.h1}  {clean}"
        if level == 2:
            self.h2 += 1
            self.h3 = 0
            return f"{self.h1}.{self.h2}  {clean}"
        if level == 3:
            self.h3 += 1
            return f"{self.h1}.{self.h2}.{self.h3}  {clean}"
        return clean


def _hex_no_hash(color: str) -> str:
    return (color or "#1E293B").lstrip("#").upper()[:6]


def _docx_rgb(color: str) -> Any:
    from docx.shared import RGBColor

    hx = _hex_no_hash(color)
    return RGBColor(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


# ---------------------------------------------------------------------------
# 1. Refined Word (.docx) Exporter (Template-Aware Publication Layout)
# ---------------------------------------------------------------------------


def _add_inline_runs_docx(
    paragraph: Any,
    text: str,
    *,
    profile: TemplateExportProfile | None = None,
) -> None:
    from docx.enum.text import WD_COLOR_INDEX
    from docx.shared import Pt

    body_font = profile.docx_body_font if profile else "Calibri"
    mono_font = profile.docx_mono_font if profile else "Consolas"
    accent_rgb = _docx_rgb(profile.accent_text if profile else "#1D4ED8")
    prose_rgb = _docx_rgb(profile.prose if profile else "#1E293B")
    code_size = Pt(max(8.5, (profile.body_size_pt - 1.0) if profile else 9.5))

    for token in _INLINE_MD_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            run.bold = True
            run.font.name = body_font
            run.font.color.rgb = prose_rgb
        elif token.startswith("==") and token.endswith("==") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            run.font.name = body_font
            run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            run.font.color.rgb = _docx_rgb("#111318")
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.font.name = mono_font
            run.font.size = code_size
            run.font.color.rgb = accent_rgb
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            mid = token.index("](")
            label = token[1:mid]
            run = paragraph.add_run(label)
            run.underline = True
            run.font.name = body_font
            run.font.color.rgb = accent_rgb
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
            run.font.name = body_font
            run.font.color.rgb = prose_rgb
        else:
            run = paragraph.add_run(token)
            run.font.name = body_font
            run.font.color.rgb = prose_rgb


def _set_cell_shading(cell: Any, hex_fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), _hex_no_hash(hex_fill))
    tc_pr.append(shd)


def _set_cell_borders(
    cell: Any,
    *,
    color: str = "CBD5E1",
    size: int = 4,
    sides: tuple[str, ...] = ("top", "bottom", "left", "right"),
    left_color: str | None = None,
    left_size: int | None = None,
) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = OxmlElement("w:tcBorders")
    for side in ("top", "bottom", "left", "right"):
        el = OxmlElement(f"w:{side}")
        if side == "left" and left_color:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(left_size or 24))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), _hex_no_hash(left_color))
        elif side in sides:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(size))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), _hex_no_hash(color))
        else:
            el.set(qn("w:val"), "none")
        tc_borders.append(el)
    tc_pr.append(tc_borders)


def _set_paragraph_border(
    paragraph: Any,
    *,
    top: tuple[str, int, str] | None = None,
    bottom: tuple[str, int, str] | None = None,
    left: tuple[str, int, str] | None = None,
) -> None:
    """Attach clean OOXML borders to a paragraph: ``(val, sz_eighths_pt, hex_color)``."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left)):
        if not spec:
            continue
        val, sz, color = spec
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "6")
        el.set(qn("w:color"), _hex_no_hash(color))
        p_bdr.append(el)
    p_pr.append(p_bdr)


def _set_docx_page_background(doc: Any, hex_bg: str) -> None:
    """Paint the Word page canvas for tinted/sepia/dark templates."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    fill = _hex_no_hash(hex_bg)
    if fill == "FFFFFF":
        return
    bg = OxmlElement("w:background")
    bg.set(qn("w:color"), fill)
    doc.element.insert(0, bg)
    settings_el = doc.settings.element
    if settings_el.find(qn("w:displayBackgroundShape")) is None:
        settings_el.append(OxmlElement("w:displayBackgroundShape"))


def _set_section_columns(section: Any, num_cols: int, *, sep: bool = False) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(max(1, min(3, num_cols))))
    cols.set(qn("w:space"), "340" if num_cols >= 3 else "420")
    if sep:
        cols.set(qn("w:sep"), "1")


def _render_docx_header_chrome(
    doc: Any,
    parsed: ParsedMarkdownDoc,
    profile: TemplateExportProfile,
    *,
    has_template: bool,
) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    ink_rgb = _docx_rgb(profile.ink)
    prose_rgb = _docx_rgb(profile.prose)
    muted_rgb = _docx_rgb(profile.muted)
    accent_rgb = _docx_rgb(profile.accent_text)
    hfont = profile.docx_heading_font
    bfont = profile.docx_body_font
    hs = profile.header_style

    if hs == "book_titlepage":
        if parsed.category:
            kp = doc.add_paragraph()
            kp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            kp.paragraph_format.space_before = Pt(8)
            kp.paragraph_format.space_after = Pt(4)
            kr = kp.add_run(parsed.category.upper())
            kr.bold = True
            kr.font.name = bfont
            kr.font.size = Pt(8.5)
            kr.font.color.rgb = accent_rgb

        tp = doc.add_paragraph()
        tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        tp.paragraph_format.space_after = Pt(6)
        tr = tp.add_run(parsed.title)
        tr.bold = True
        tr.font.name = hfont
        tr.font.size = Pt(24)
        tr.font.color.rgb = ink_rgb

        if parsed.subtitle:
            sp = doc.add_paragraph()
            sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            sp.paragraph_format.space_after = Pt(6)
            sr = sp.add_run(parsed.subtitle)
            sr.italic = True
            sr.font.name = bfont
            sr.font.size = Pt(11.5)
            sr.font.color.rgb = muted_rgb

        by_parts = [p for p in (f"By {parsed.author}" if parsed.author else "", parsed.date) if p]
        bp = doc.add_paragraph()
        bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        bp.paragraph_format.space_after = Pt(16)
        _set_paragraph_border(bp, bottom=("single", 6, profile.rule))
        br = bp.add_run("  ·  ".join(by_parts))
        br.italic = True
        br.font.name = bfont
        br.font.size = Pt(9.5)
        br.font.color.rgb = muted_rgb
        return

    if hs == "masthead":
        paper_name = (
            parsed.publication
            or (f"The {parsed.domain} Chronicle" if parsed.domain else "The Local Broadsheet")
        ).upper()
        mp = doc.add_paragraph()
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mp.paragraph_format.space_after = Pt(4)
        _set_paragraph_border(
            mp, top=("double", 12, profile.ink), bottom=("single", 6, profile.ink)
        )
        mr = mp.add_run(paper_name)
        mr.bold = True
        mr.font.name = hfont
        mr.font.size = Pt(20)
        mr.font.color.rgb = ink_rgb

        meta_items = [
            parsed.issue_number or "ARCHIVE EDITION",
            parsed.date,
            (parsed.category or "FEATURE").upper(),
            profile.template_name.upper(),
        ]
        meta_p = doc.add_paragraph()
        meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        meta_p.paragraph_format.space_after = Pt(10)
        _set_paragraph_border(meta_p, bottom=("double", 8, profile.ink))
        metar = meta_p.add_run("   |   ".join(meta_items))
        metar.font.name = bfont
        metar.font.size = Pt(8)
        metar.font.color.rgb = muted_rgb

        hp = doc.add_paragraph()
        hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        hp.paragraph_format.space_after = Pt(4)
        hr = hp.add_run(parsed.title)
        hr.bold = True
        hr.font.name = hfont
        hr.font.size = Pt(23)
        hr.font.color.rgb = ink_rgb

        if parsed.subtitle:
            dp = doc.add_paragraph()
            dp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            dp.paragraph_format.space_after = Pt(12)
            dr = dp.add_run(parsed.subtitle)
            dr.italic = True
            dr.font.name = bfont
            dr.font.size = Pt(11)
            dr.font.color.rgb = muted_rgb
        return

    if hs == "magazine_hero":
        align = WD_ALIGN_PARAGRAPH.CENTER if profile.header_centered else WD_ALIGN_PARAGRAPH.LEFT
        if parsed.category:
            kp = doc.add_paragraph()
            kp.alignment = align
            kp.paragraph_format.space_after = Pt(3)
            kr = kp.add_run(parsed.category.upper())
            kr.bold = True
            kr.font.name = hfont
            kr.font.size = Pt(8.5)
            kr.font.color.rgb = accent_rgb

        tp = doc.add_paragraph()
        tp.alignment = align
        tp.paragraph_format.space_after = Pt(5)
        tr = tp.add_run(parsed.title)
        tr.bold = True
        tr.font.name = hfont
        tr.font.size = Pt(24)
        tr.font.color.rgb = ink_rgb

        if parsed.subtitle:
            sp = doc.add_paragraph()
            sp.alignment = align
            sp.paragraph_format.space_after = Pt(6)
            sr = sp.add_run(parsed.subtitle)
            sr.italic = True
            sr.font.name = bfont
            sr.font.size = Pt(11.5)
            sr.font.color.rgb = muted_rgb

        by_parts = [p for p in (f"By {parsed.author}" if parsed.author else "", parsed.date) if p]
        bp = doc.add_paragraph()
        bp.alignment = align
        bp.paragraph_format.space_after = Pt(14)
        _set_paragraph_border(bp, bottom=("single", 8, profile.accent_text))
        br = bp.add_run("  ·  ".join(by_parts))
        br.font.name = hfont
        br.font.size = Pt(9)
        br.font.color.rgb = muted_rgb
        return

    if hs == "academic_abstract":
        align = (
            WD_ALIGN_PARAGRAPH.LEFT if profile.header_left_accent_bar else WD_ALIGN_PARAGRAPH.CENTER
        )
        tp = doc.add_paragraph()
        tp.alignment = align
        tp.paragraph_format.space_after = Pt(4)
        if profile.header_left_accent_bar:
            tp.paragraph_format.left_indent = Inches(0.14)
            _set_paragraph_border(tp, left=("single", 24, profile.accent))
        tr = tp.add_run(parsed.title)
        tr.bold = True
        tr.font.name = hfont
        tr.font.size = Pt(19)
        tr.font.color.rgb = ink_rgb

        if parsed.author:
            ap = doc.add_paragraph()
            ap.alignment = align
            ap.paragraph_format.space_after = Pt(2)
            if profile.header_left_accent_bar:
                ap.paragraph_format.left_indent = Inches(0.14)
            ar = ap.add_run(parsed.author)
            ar.font.name = bfont
            ar.font.size = Pt(10.5)
            ar.font.color.rgb = prose_rgb

        dp = doc.add_paragraph()
        dp.alignment = align
        dp.paragraph_format.space_after = Pt(10)
        if profile.header_left_accent_bar:
            dp.paragraph_format.left_indent = Inches(0.14)
        dr = dp.add_run("  ·  ".join(p for p in (parsed.date, parsed.category, parsed.domain) if p))
        dr.font.name = bfont
        dr.font.size = Pt(8.5)
        dr.font.color.rgb = muted_rgb

        abstract_text = parsed.abstract or parsed.subtitle
        if abstract_text:
            tbl = doc.add_table(rows=1, cols=1)
            cell = tbl.cell(0, 0)
            _set_cell_shading(cell, profile.surface_bg)
            _set_cell_borders(
                cell,
                color=profile.accent_text,
                size=8,
                sides=("top", "bottom"),
            )
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(4)
            cp.paragraph_format.space_after = Pt(3)
            lbl = cp.add_run("ABSTRACT\n")
            lbl.bold = True
            lbl.font.name = hfont
            lbl.font.size = Pt(8.5)
            lbl.font.color.rgb = accent_rgb
            ab = cp.add_run(abstract_text)
            ab.italic = True
            ab.font.name = bfont
            ab.font.size = Pt(9.5)
            ab.font.color.rgb = prose_rgb
            sp_after = doc.add_paragraph()
            sp_after.paragraph_format.space_after = Pt(6)
        return

    if hs == "zine_banner":
        tbl = doc.add_table(rows=1, cols=1)
        cell = tbl.cell(0, 0)
        _set_cell_shading(cell, profile.accent)
        _set_cell_borders(cell, color=profile.ink, size=18)
        cp = cell.paragraphs[0]
        cp.paragraph_format.space_before = Pt(6)
        cp.paragraph_format.space_after = Pt(4)
        badges = [b for b in (parsed.category, parsed.date, parsed.issue_number, *parsed.tags) if b]
        if badges:
            br = cp.add_run("  /  ".join(b.upper() for b in badges[:4]) + "\n")
            br.bold = True
            br.font.name = profile.docx_mono_font
            br.font.size = Pt(8)
            br.font.color.rgb = _docx_rgb(profile.accent_on_fill)
        tr = cp.add_run(parsed.title.upper())
        tr.bold = True
        tr.font.name = hfont
        tr.font.size = Pt(21)
        tr.font.color.rgb = _docx_rgb(profile.accent_on_fill)
        if parsed.subtitle:
            sr = cp.add_run(f"\n{parsed.subtitle}")
            sr.bold = True
            sr.font.name = bfont
            sr.font.size = Pt(10)
            sr.font.color.rgb = _docx_rgb(profile.accent_on_fill)
        sp_after = doc.add_paragraph()
        sp_after.paragraph_format.space_after = Pt(8)
        return

    # Standard editorial header
    t_para = doc.add_paragraph()
    t_para.paragraph_format.space_after = Pt(4)
    t_run = t_para.add_run(parsed.title)
    t_run.bold = True
    t_run.font.name = hfont
    t_run.font.size = Pt(22)
    t_run.font.color.rgb = ink_rgb

    sub_bits: list[str] = []
    if parsed.subtitle:
        sub_bits.append(parsed.subtitle)
    if parsed.author:
        sub_bits.append(f"By {parsed.author}")
    if has_template:
        sub_bits.append(parsed.date)
    else:
        sub_bits.append(f"Exported {datetime.now(UTC).strftime('%B %d, %Y')}")
    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(12)
    _set_paragraph_border(sub_p, bottom=("single", 8, profile.accent_text))
    sub_run = sub_p.add_run("  ·  ".join(sub_bits))
    sub_run.font.name = bfont
    sub_run.font.size = Pt(9.5)
    sub_run.font.color.rgb = muted_rgb


def export_word_docx(
    title: str,
    content: str,
    *,
    filename: str = "",
    template: MarkdownTemplateSpec | None = None,
    paper_tone: str | None = None,
    font_size_px: float | None = None,
    line_height: float | None = None,
) -> ExportedDocument:
    """Generate a template-styled Word (.docx) document from Markdown content."""
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.shared import Inches, Pt

    title = _xml_safe(title)
    content = _xml_safe(content)

    profile = resolve_template_profile(
        template,
        paper_tone=paper_tone,
        font_size_px=font_size_px,
        line_height=line_height,
    )
    parsed = parse_document_frontmatter(
        content,
        fallback_title=title,
        strip_duplicate_h1=(profile.header_style != "standard"),
    )

    doc = Document()
    _set_docx_page_background(doc, profile.page_bg)

    muted_rgb = _docx_rgb(profile.muted)
    ink_rgb = _docx_rgb(profile.ink)
    prose_rgb = _docx_rgb(profile.prose)
    accent_rgb = _docx_rgb(profile.accent_text)

    def _style_section(sec: Any) -> None:
        sec.top_margin = Inches(profile.margin_in)
        sec.bottom_margin = Inches(profile.margin_in)
        sec.left_margin = Inches(profile.margin_in)
        sec.right_margin = Inches(profile.margin_in)
        if profile.running_header:
            hp = sec.header.paragraphs[0]
            hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _set_paragraph_border(hp, bottom=("single", 4, profile.rule))
            hdr_bits = [b.upper() for b in (parsed.author, parsed.title[:56]) if b]
            hrun = hp.add_run("  ·  ".join(hdr_bits))
            hrun.font.name = profile.docx_body_font
            hrun.font.size = Pt(8)
            hrun.font.color.rgb = muted_rgb
        fp = sec.footer.paragraphs[0]
        fp.alignment = (
            WD_ALIGN_PARAGRAPH.CENTER
            if profile.header_style in ("book_titlepage", "masthead", "academic_abstract")
            else WD_ALIGN_PARAGRAPH.LEFT
        )
        foot_txt = (
            f"Typeset in {profile.template_name} · {parsed.author or parsed.title} · {parsed.date}"
            if template is not None
            else f"{parsed.title} · Generated {datetime.now(UTC).strftime('%Y-%m-%d')}"
        )
        frun = fp.add_run(foot_txt)
        frun.font.name = profile.docx_body_font
        frun.font.size = Pt(8.5)
        frun.font.color.rgb = muted_rgb

    for sec in doc.sections:
        _style_section(sec)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = profile.docx_body_font
    normal_style.font.size = Pt(profile.body_size_pt)
    normal_style.font.color.rgb = prose_rgb
    normal_style.paragraph_format.line_spacing = profile.line_height

    # Full-width publication header
    _render_docx_header_chrome(doc, parsed, profile, has_template=(template is not None))

    # For multi-column templates, add a continuous section break so body flows cleanly into columns
    if profile.columns >= 2:
        body_sec = doc.add_section(WD_SECTION.CONTINUOUS)
        body_sec.top_margin = Inches(profile.margin_in)
        body_sec.bottom_margin = Inches(profile.margin_in)
        body_sec.left_margin = Inches(profile.margin_in)
        body_sec.right_margin = Inches(profile.margin_in)
        _set_section_columns(
            body_sec,
            profile.columns,
            sep=(profile.header_style == "masthead"),
        )

    blocks = _parse_markdown_blocks(parsed.body_markdown)
    counters = _SectionCounter(profile.section_counters)
    table_count = 0
    seen_any_block = False
    need_drop_cap = profile.drop_cap
    prev_was_para = False

    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = min(int(blk["level"]), 3)
            if profile.chapter_breaks and lvl == 1 and seen_any_block:
                doc.add_page_break()
                if profile.drop_cap:
                    need_drop_cap = True
            seen_any_block = True
            prev_was_para = False

            heading_txt = counters.format_heading(lvl, blk["text"].replace("**", ""))
            if lvl == 2 and profile.h2_uppercase:
                heading_txt = heading_txt.upper()

            h = doc.add_heading(level=lvl)
            h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            h.paragraph_format.space_after = Pt(4)
            h.paragraph_format.keep_with_next = True
            if lvl == 2 and profile.h2_bottom_rule:
                _set_paragraph_border(h, bottom=("single", 6, profile.rule))
            run = h.add_run(heading_txt)
            run.font.name = profile.docx_heading_font
            run.font.bold = True
            run.font.size = Pt(
                profile.body_size_pt + (5.5 if lvl == 1 else (3.0 if lvl == 2 else 1.5))
            )
            if lvl == 2 and profile.h2_underline:
                run.underline = True
            run.font.color.rgb = ink_rgb if lvl == 1 else (accent_rgb if lvl == 2 else ink_rgb)
        elif btype == "hr":
            seen_any_block = True
            prev_was_para = False
            hrp = doc.add_paragraph()
            hrp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            hrp.paragraph_format.space_before = Pt(8)
            hrp.paragraph_format.space_after = Pt(8)
            if profile.ornamental_hr:
                orun = hrp.add_run(profile.ornamental_hr)
                orun.font.name = profile.docx_heading_font
                orun.font.size = Pt(11)
                orun.font.color.rgb = accent_rgb
            else:
                _set_paragraph_border(hrp, bottom=("single", 6, profile.rule))
        elif btype == "task":
            seen_any_block = True
            prev_was_para = False
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_after = Pt(3)
            box = "☑  " if blk["checked"] else "☐  "
            r_box = p.add_run(box)
            r_box.font.color.rgb = accent_rgb
            _add_inline_runs_docx(p, blk["text"], profile=profile)
        elif btype == "bullet":
            seen_any_block = True
            prev_was_para = False
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs_docx(p, blk["text"], profile=profile)
        elif btype == "numbered":
            seen_any_block = True
            prev_was_para = False
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs_docx(p, blk["text"], profile=profile)
        elif btype == "callout":
            seen_any_block = True
            prev_was_para = False
            tbl = doc.add_table(rows=1, cols=1)
            cell = tbl.cell(0, 0)
            _set_cell_shading(cell, profile.quote_bg)
            _set_cell_borders(
                cell,
                color=profile.rule,
                size=4,
                sides=("top", "bottom", "right"),
                left_color=profile.accent,
                left_size=24,
            )
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(4)
            cp.paragraph_format.space_after = Pt(4)
            kr = cp.add_run(f"{blk['title']}\n")
            kr.bold = True
            kr.font.name = profile.docx_heading_font
            kr.font.size = Pt(profile.body_size_pt)
            kr.font.color.rgb = accent_rgb
            if blk["text"]:
                _add_inline_runs_docx(cp, blk["text"], profile=profile)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif btype == "quote":
            seen_any_block = True
            prev_was_para = False
            p = doc.add_paragraph()
            if profile.pull_quotes:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.left_indent = Inches(0.28)
                p.paragraph_format.right_indent = Inches(0.28)
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(8)
                _set_paragraph_border(
                    p,
                    top=("single", 8, profile.accent_text),
                    bottom=("single", 8, profile.accent_text),
                )
                r = p.add_run(f"“{blk['text']}”")
                r.italic = True
                r.font.name = profile.docx_heading_font
                r.font.size = Pt(profile.body_size_pt + 2.0)
                r.font.color.rgb = ink_rgb
            else:
                p.paragraph_format.left_indent = Inches(0.28)
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(6)
                _set_paragraph_border(p, left=("single", 18, profile.accent_text))
                r = p.add_run(blk["text"])
                r.italic = True
                r.font.name = profile.docx_body_font
                r.font.color.rgb = muted_rgb
        elif btype == "code":
            seen_any_block = True
            prev_was_para = False
            tbl = doc.add_table(rows=1, cols=1)
            cell = tbl.cell(0, 0)
            _set_cell_shading(cell, profile.code_bg)
            _set_cell_borders(
                cell,
                color=profile.ink if profile.brutalist_borders else profile.rule,
                size=14 if profile.brutalist_borders else 4,
                sides=("top", "bottom", "left", "right"),
                left_color=None if profile.brutalist_borders else profile.accent_text,
                left_size=16,
            )
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(4)
            cp.paragraph_format.space_after = Pt(4)
            cr = cp.add_run(blk["text"])
            cr.font.name = profile.docx_mono_font
            cr.font.size = Pt(8.8)
            cr.font.color.rgb = ink_rgb
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif btype == "table":
            rows = blk["rows"]
            if not rows:
                continue
            seen_any_block = True
            prev_was_para = False
            table_count += 1
            ncols = max(len(r) for r in rows)
            tbl = doc.add_table(rows=len(rows), cols=ncols)
            tbl.style = "Table Grid"
            for r_idx, row_vals in enumerate(rows):
                tr_pr = tbl.rows[r_idx]._tr.get_or_add_trPr()
                tr_pr.append(OxmlElement("w:cantSplit"))
                if r_idx == 0:
                    tr_pr.append(OxmlElement("w:tblHeader"))
                for c_idx in range(ncols):
                    cell = tbl.cell(r_idx, c_idx)
                    val = row_vals[c_idx] if c_idx < len(row_vals) else ""
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.space_before = Pt(3)
                    cp.paragraph_format.space_after = Pt(3)
                    if r_idx == 0:
                        _set_cell_shading(cell, profile.table_header_bg)
                        r = cp.add_run(val.replace("**", ""))
                        r.bold = True
                        r.font.name = profile.docx_heading_font
                        r.font.size = Pt(max(8.5, profile.body_size_pt - 0.5))
                        r.font.color.rgb = _docx_rgb(profile.table_header_fg)
                    else:
                        if r_idx % 2 == 0:
                            _set_cell_shading(cell, profile.table_zebra_bg)
                        _add_inline_runs_docx(cp, val, profile=profile)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        else:
            seen_any_block = True
            txt = blk["text"]
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(5.5 if profile.indent_paragraphs else 6.5)
            p.paragraph_format.line_spacing = profile.line_height
            if profile.columns >= 2 or profile.header_style == "book_titlepage":
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

            if need_drop_cap and len(txt) >= 20 and txt[0].isalpha():
                need_drop_cap = False
                dc = p.add_run(txt[0])
                dc.bold = True
                dc.font.name = profile.docx_heading_font
                dc.font.size = Pt(profile.body_size_pt * 2.0)
                dc.font.color.rgb = ink_rgb
                _add_inline_runs_docx(p, txt[1:], profile=profile)
            else:
                if profile.indent_paragraphs and prev_was_para:
                    p.paragraph_format.first_line_indent = Inches(0.24)
                _add_inline_runs_docx(p, txt, profile=profile)
            prev_was_para = True

    buf = io.BytesIO()
    doc.save(buf)
    out_name = _ensure_ext(filename, "docx", parsed.title)
    tpl_tag = f" · {profile.template_name}" if template is not None else ""
    summary = f"Word{tpl_tag} · {len(blocks)} blocks" + (
        f" · {table_count} table{'s' if table_count != 1 else ''}" if table_count else ""
    )
    return ExportedDocument(
        filename=out_name,
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        file_format="docx",
        content_bytes=buf.getvalue(),
        summary=summary,
        extracted_text=parsed.body_markdown[:12_000],
    )


# ---------------------------------------------------------------------------
# 2. Refined Excel (.xlsx) Exporter (Auto-Fix JSON + Multi-Sheet + Formulas)
# ---------------------------------------------------------------------------


def _coerce_excel_cell(val: Any) -> tuple[Any, str | None]:
    """Convert numeric/currency/percent strings cleanly while preserving Excel formulas."""
    if val is None or isinstance(val, (int, float, bool)):
        return val, None
    s = str(val).strip()
    if not s:
        return "", None
    if s.startswith("="):
        return s, None
    cm = _CURRENCY_RE.match(s)
    if cm:
        num = float(cm.group(1).replace(",", ""))
        return num, "$#,##0.00" if "." in cm.group(1) else "$#,##0"
    pm = _PERCENT_RE.match(s)
    if pm:
        return float(pm.group(1)) / 100.0, "0.0%"
    if _INT_RE.match(s) and not (len(s) > 1 and s.startswith("0")):
        return int(s), "#,##0"
    if _FLOAT_RE.match(s):
        return float(s), "#,##0.00"
    return s, None


def export_excel_xlsx(
    filename: str,
    data_or_markdown: str,
    *,
    default_sheet: str = "Sheet1",
    template: MarkdownTemplateSpec | None = None,
    paper_tone: str | None = None,
) -> ExportedDocument:
    """Generate a styled multi-sheet Excel (.xlsx) workbook with auto-fixed table extraction."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    data_or_markdown = _xml_safe(data_or_markdown)
    default_sheet = _xml_safe(default_sheet)
    profile = resolve_template_profile(template, paper_tone=paper_tone)

    # Strip YAML frontmatter when input is Markdown so metadata never pollutes rows
    clean_input = data_or_markdown
    if clean_input.lstrip().startswith("---"):
        clean_input = parse_document_frontmatter(
            clean_input, fallback_title=default_sheet
        ).body_markdown

    sheets = extract_sheets_data(clean_input, default_sheet=default_sheet)
    if not sheets:
        raise ValueError("Could not find valid table or structured data for Excel export.")

    wb = Workbook()
    hdr_hex = _hex_no_hash(profile.table_header_bg)
    hdr_fg_hex = _hex_no_hash(profile.table_header_fg)
    zebra_hex = _hex_no_hash(profile.table_zebra_bg if not profile.is_dark else "#F8FAFC")
    rule_hex = _hex_no_hash(profile.rule if not profile.is_dark else "#CBD5E1")

    header_fill = PatternFill(start_color=hdr_hex, end_color=hdr_hex, fill_type="solid")
    zebra_fill = PatternFill(start_color=zebra_hex, end_color=zebra_hex, fill_type="solid")
    header_font = Font(name=profile.docx_heading_font, size=11, bold=True, color=hdr_fg_hex)
    body_font = Font(name=profile.docx_body_font, size=10.5, color="1E293B")
    thin_side = Side(style="thin", color=rule_hex)
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    total_rows = 0
    for idx, (sheet_name, rows) in enumerate(sheets):
        ws = wb.active if idx == 0 else wb.create_sheet(title=sheet_name)
        ws.title = sheet_name
        ws.freeze_panes = "A2"
        col_widths: dict[int, int] = {}

        for r_idx, row in enumerate(rows, 1):
            total_rows += 1
            row_list = list(row) if isinstance(row, (list, tuple)) else [row]
            for c_idx, raw_val in enumerate(row_list, 1):
                coerced, num_fmt = (
                    (str(raw_val), None) if r_idx == 1 else _coerce_excel_cell(raw_val)
                )
                cell = ws.cell(row=r_idx, column=c_idx, value=coerced)
                cell.border = cell_border
                if r_idx == 1:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                else:
                    cell.font = body_font
                    if r_idx % 2 == 1:
                        cell.fill = zebra_fill
                    if num_fmt:
                        cell.number_format = num_fmt
                    is_num = isinstance(coerced, (int, float)) and not isinstance(coerced, bool)
                    cell.alignment = Alignment(
                        horizontal="right" if is_num else "left",
                        vertical="center",
                        wrap_text=True,
                    )
                display_len = len(str(raw_val or ""))
                col_widths[c_idx] = max(col_widths.get(c_idx, 10), min(display_len + 4, 48))

        if rows:
            max_col = max(len(r) for r in rows)
            ws.auto_filter.ref = f"A1:{get_column_letter(max_col)}{len(rows)}"
            ws.row_dimensions[1].height = 24
        for c_idx, width in col_widths.items():
            ws.column_dimensions[get_column_letter(c_idx)].width = max(10, width)

    buf = io.BytesIO()
    wb.save(buf)
    out_name = _ensure_ext(filename, "xlsx", default_sheet)
    n_sheets = len(sheets)
    summary = f"Excel · {n_sheets} sheet{'s' if n_sheets != 1 else ''} · {total_rows} rows"
    return ExportedDocument(
        filename=out_name,
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        file_format="xlsx",
        content_bytes=buf.getvalue(),
        summary=summary,
        extracted_text=data_or_markdown[:12_000],
    )


# ---------------------------------------------------------------------------
# 3. Refined PowerPoint (.pptx) 16:9 Presentation Exporter
# ---------------------------------------------------------------------------


def export_pptx_deck(
    filename: str,
    title: str,
    slides_content: str,
    *,
    theme: Literal["dark", "light"] = "dark",
    template: MarkdownTemplateSpec | None = None,
    paper_tone: str | None = None,
) -> ExportedDocument:
    """Generate a template-styled 16:9 PowerPoint (.pptx) presentation from JSON or Markdown."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    title = _xml_safe(title)
    slides_content = _xml_safe(slides_content)

    # Strip YAML frontmatter cleanly when Markdown is passed
    parsed: ParsedMarkdownDoc | None = None
    body_for_slides = slides_content
    if slides_content.lstrip().startswith("---"):
        parsed = parse_document_frontmatter(slides_content, fallback_title=title)
        body_for_slides = parsed.body_markdown
        title = parsed.title

    slides = parse_slides_from_text(body_for_slides)
    if not slides:
        raise ValueError("No valid slides found in input for PowerPoint export.")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    def _pptx_rgb(hex_c: str) -> Any:
        hx = _hex_no_hash(hex_c)
        return RGBColor(int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))

    if template is not None:
        profile = resolve_template_profile(template, paper_tone=paper_tone)
        bg_rgb = _pptx_rgb(profile.page_bg)
        title_rgb = _pptx_rgb(profile.ink)
        body_rgb = _pptx_rgb(profile.prose)
        muted_rgb = _pptx_rgb(profile.muted)
        accent_rgb = _pptx_rgb(profile.accent)
        tbl_hdr_rgb = _pptx_rgb(profile.table_header_bg)
        tbl_hdr_fg_rgb = _pptx_rgb(profile.table_header_fg)
        tbl_row_rgb = _pptx_rgb(profile.surface_bg)
        head_font = profile.docx_heading_font
        body_font = profile.docx_body_font
    elif theme == "light":
        bg_rgb = RGBColor(0xF8, 0xFA, 0xFC)
        title_rgb = RGBColor(0x0F, 0x17, 0x2A)
        body_rgb = RGBColor(0x33, 0x41, 0x55)
        muted_rgb = RGBColor(0x64, 0x74, 0x8B)
        accent_rgb = RGBColor(0x25, 0x63, 0xEB)
        tbl_hdr_rgb = RGBColor(0x1E, 0x29, 0x3B)
        tbl_hdr_fg_rgb = RGBColor(0xFF, 0xFF, 0xFF)
        tbl_row_rgb = RGBColor(0xFF, 0xFF, 0xFF)
        head_font = "Calibri"
        body_font = "Calibri"
    else:
        bg_rgb = RGBColor(0x0F, 0x11, 0x17)
        title_rgb = RGBColor(0xF8, 0xFA, 0xFC)
        body_rgb = RGBColor(0xCB, 0xD5, 0xE1)
        muted_rgb = RGBColor(0x94, 0xA3, 0xB8)
        accent_rgb = RGBColor(0x60, 0xA5, 0xFA)
        tbl_hdr_rgb = RGBColor(0x1E, 0x29, 0x3B)
        tbl_hdr_fg_rgb = RGBColor(0xFF, 0xFF, 0xFF)
        tbl_row_rgb = RGBColor(0x18, 0x1C, 0x26)
        head_font = "Calibri"
        body_font = "Calibri"

    def _paint_bg(slide: Any) -> None:
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = bg_rgb

    # Cover Slide
    cover = prs.slides.add_slide(blank_layout)
    _paint_bg(cover)
    bar = cover.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.2), Inches(1.4), Inches(0.1)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_rgb
    bar.line.fill.background()

    tb = cover.shapes.add_textbox(Inches(0.85), Inches(2.5), Inches(11.6), Inches(2.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p_title = tf.paragraphs[0]
    p_title.text = title.strip() or "Presentation"
    p_title.font.name = head_font
    p_title.font.size = Pt(42)
    p_title.font.bold = True
    p_title.font.color.rgb = title_rgb

    p_sub = tf.add_paragraph()
    cover_meta = []
    if parsed and parsed.subtitle:
        cover_meta.append(parsed.subtitle)
    if parsed and parsed.author:
        cover_meta.append(f"By {parsed.author}")
    cover_meta.append(f"{len(slides)} Slides")
    cover_meta.append((parsed.date if parsed else "") or datetime.now(UTC).strftime("%B %d, %Y"))
    p_sub.text = " · ".join(c for c in cover_meta if c)
    p_sub.space_before = Pt(14)
    p_sub.font.name = body_font
    p_sub.font.size = Pt(16)
    p_sub.font.color.rgb = muted_rgb

    # Content Slides
    for idx, item in enumerate(slides, 1):
        sl = prs.slides.add_slide(blank_layout)
        _paint_bg(sl)

        # Title bar + subtle accent rule
        title_box = sl.shapes.add_textbox(Inches(0.75), Inches(0.5), Inches(11.8), Inches(0.9))
        ttf = title_box.text_frame
        ttf.word_wrap = True
        tp = ttf.paragraphs[0]
        tp.text = str(item.get("title") or f"Slide {idx}").replace("**", "")[:110]
        tp.font.name = head_font
        tp.font.size = Pt(28)
        tp.font.bold = True
        tp.font.color.rgb = title_rgb

        rule = sl.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(1.42), Inches(11.8), Inches(0.03)
        )
        rule.fill.solid()
        rule.fill.fore_color.rgb = accent_rgb
        rule.line.fill.background()

        content_raw = str(item.get("content") or "").strip()
        md_tables = extract_markdown_tables(content_raw)
        if md_tables:
            _, rows = md_tables[0]
            rows = rows[:8]
            ncols = max(len(r) for r in rows)
            tbl_shape = sl.shapes.add_table(
                len(rows), ncols, Inches(0.75), Inches(1.75), Inches(11.8), Inches(4.6)
            )
            tbl = tbl_shape.table
            for r_i, r_vals in enumerate(rows):
                for c_i in range(ncols):
                    cell = tbl.cell(r_i, c_i)
                    cell.text = (r_vals[c_i] if c_i < len(r_vals) else "").replace("**", "")[:140]
                    for p in cell.text_frame.paragraphs:
                        p.font.name = body_font
                        p.font.size = Pt(14 if r_i == 0 else 13)
                        p.font.bold = r_i == 0
                        p.font.color.rgb = tbl_hdr_fg_rgb if r_i == 0 else body_rgb
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = tbl_hdr_rgb if r_i == 0 else tbl_row_rgb
        else:
            body_box = sl.shapes.add_textbox(Inches(0.85), Inches(1.75), Inches(11.6), Inches(4.9))
            btf = body_box.text_frame
            btf.word_wrap = True
            bullet_lines = [ln.strip() for ln in content_raw.splitlines() if ln.strip()][:10]
            for b_idx, ln in enumerate(bullet_lines):
                p = btf.paragraphs[0] if b_idx == 0 else btf.add_paragraph()
                clean_ln = re.sub(r"^[-*•+]\s+", "", ln).replace("**", "")
                p.text = f"•  {clean_ln}"
                p.space_after = Pt(12)
                p.font.name = body_font
                p.font.size = Pt(18 if len(bullet_lines) <= 6 else 15)
                p.font.color.rgb = body_rgb

        # Footer slide number
        foot = sl.shapes.add_textbox(Inches(0.75), Inches(6.95), Inches(11.8), Inches(0.35))
        fp = foot.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.RIGHT
        fp.text = f"{title[:48]}  |  {idx + 1} / {len(slides) + 1}"
        fp.font.name = body_font
        fp.font.size = Pt(10.5)
        fp.font.color.rgb = muted_rgb

        notes_txt = str(item.get("notes") or "").strip()
        if notes_txt:
            sl.notes_slide.notes_text_frame.text = notes_txt

    buf = io.BytesIO()
    prs.save(buf)
    out_name = _ensure_ext(filename, "pptx", title)
    summary = f"PowerPoint · {len(slides) + 1} slides (16:9)"
    return ExportedDocument(
        filename=out_name,
        mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        file_format="pptx",
        content_bytes=buf.getvalue(),
        summary=summary,
        extracted_text=body_for_slides[:12_000],
    )


# ---------------------------------------------------------------------------
# 4. Refined PDF (.pdf) Exporter (Template-Driven Publication Typesetting)
# ---------------------------------------------------------------------------


def _md_inline_to_reportlab(
    text: str,
    *,
    bold_font: str = "Helvetica-Bold",
    italic_font: str = "Helvetica-Oblique",
    mono_font: str = "Courier",
    accent_color: str = "#1D4ED8",
    highlight_bg: str = "#FEF08A",
    highlight_fg: str = "#111318",
) -> str:
    """Safely convert inline Markdown (bold, italic, highlight, code, link) to ReportLab XML."""
    parts: list[str] = []
    for token in _INLINE_MD_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            parts.append(f'<font name="{bold_font}">{xml_escape(token[2:-2])}</font>')
        elif token.startswith("==") and token.endswith("==") and len(token) > 4:
            parts.append(
                f'<font backColor="{highlight_bg}" color="{highlight_fg}">'
                f"{xml_escape(token[2:-2])}</font>"
            )
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            parts.append(
                f'<font name="{mono_font}" color="{accent_color}">{xml_escape(token[1:-1])}</font>'
            )
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            mid = token.index("](")
            label = token[1:mid]
            parts.append(f'<font color="{accent_color}"><u>{xml_escape(label)}</u></font>')
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            parts.append(f'<font name="{italic_font}">{xml_escape(token[1:-1])}</font>')
        else:
            parts.append(xml_escape(token))
    return "".join(parts)


def _make_drop_cap_flowable(
    text: str,
    *,
    body_style: Any,
    cap_font: str,
    cap_color: Any,
    inline_kwargs: dict[str, str],
) -> Any:
    """Create a genuine 2-line floated typographic Drop Cap flowable (like Penguin Classic)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.platypus import Flowable, Paragraph

    first_char = text[0].upper()
    rest_text = text[1:]

    class _DropCapParagraph(Flowable):
        def __init__(self) -> None:
            super().__init__()
            self._width = 0.0
            self._height = 0.0
            self._cap_size = round(body_style.fontSize * 2.75, 1)
            self._cap_box_w = 0.0
            self._side_lines: list[Any] = []
            self._rem_para: Any = None
            self._fallback_para: Any = None
            self.spaceAfter = body_style.spaceAfter

        def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
            self._width = availWidth
            cap_w = pdfmetrics.stringWidth(first_char, cap_font, self._cap_size)
            self._cap_box_w = cap_w + 7.5
            side_w = availWidth - self._cap_box_w

            if side_w < 110 or len(rest_text) < 20:
                self._fallback_para = Paragraph(
                    _md_inline_to_reportlab(text, **inline_kwargs), body_style
                )
                w, h = self._fallback_para.wrap(availWidth, availHeight)
                self._height = h
                return w, h

            # Layout lines 1..2 beside the drop cap, then flow remaining words full-width cleanly
            words = rest_text.split(" ")
            body_font = body_style.fontName
            body_sz = body_style.fontSize
            leading = body_style.leading

            def _plain_w(s: str) -> float:
                plain = re.sub(r"(\*\*|==|`|\*)", "", s)
                return float(pdfmetrics.stringWidth(plain, body_font, body_sz))

            side_line_strs: list[str] = []
            idx = 0
            for _line_no in range(2):
                buf_words: list[str] = []
                while idx < len(words):
                    cand = " ".join([*buf_words, words[idx]])
                    if buf_words and _plain_w(cand) > side_w:
                        break
                    buf_words.append(words[idx])
                    idx += 1
                if buf_words:
                    side_line_strs.append(" ".join(buf_words))

            from reportlab.lib.styles import ParagraphStyle

            side_style = ParagraphStyle(
                f"{body_style.name}_DCSide",
                parent=body_style,
                firstLineIndent=0,
                spaceBefore=0,
                spaceAfter=0,
                alignment=0,
            )
            self._side_lines = []
            side_total_h = 0.0
            for ln_s in side_line_strs:
                p = Paragraph(_md_inline_to_reportlab(ln_s, **inline_kwargs), side_style)
                _, lh = p.wrap(side_w, availHeight)
                self._side_lines.append((p, lh))
                side_total_h += lh

            cap_block_h = max(side_total_h, leading * 2.05)

            rem_str = " ".join(words[idx:]).strip()
            rem_h = 0.0
            if rem_str:
                rem_style = ParagraphStyle(
                    f"{body_style.name}_DCRem",
                    parent=body_style,
                    firstLineIndent=0,
                    spaceBefore=0,
                    spaceAfter=0,
                )
                self._rem_para = Paragraph(
                    _md_inline_to_reportlab(rem_str, **inline_kwargs), rem_style
                )
                _, rem_h = self._rem_para.wrap(availWidth, availHeight)
            else:
                self._rem_para = None

            self._height = cap_block_h + rem_h
            return availWidth, self._height

        def draw(self) -> None:
            c = self.canv
            if self._fallback_para is not None:
                self._fallback_para.drawOn(c, 0, 0)
                return
            leading = body_style.leading
            cap_block_h = max(sum(h for _, h in self._side_lines), leading * 2.05)
            top_y = self._height

            # Draw oversized typographic initial aligned with the top cap-height of line 1
            c.saveState()
            c.setFont(cap_font, self._cap_size)
            c.setFillColor(cap_color)
            cap_baseline = top_y - (self._cap_size * 0.78)
            c.drawString(0, cap_baseline, first_char)
            c.restoreState()

            # Draw lines 1..2 beside the drop cap
            cur_y = top_y
            for p, lh in self._side_lines:
                cur_y -= lh
                p.drawOn(c, self._cap_box_w, cur_y)

            # Draw remaining lines across the full column width
            if self._rem_para is not None:
                rem_y = top_y - cap_block_h - self._rem_para.height
                self._rem_para.drawOn(c, 0, max(0.0, rem_y))

    return _DropCapParagraph()


def _build_pdf_header_flowables(
    parsed: ParsedMarkdownDoc,
    profile: TemplateExportProfile,
    *,
    head_quad: tuple[str, str, str, str],
    body_quad: tuple[str, str, str, str],
    mono_quad: tuple[str, str, str, str],
    avail_w: float,
    has_template: bool,
) -> list[Any]:
    """Build publication header flowables for all 6 declarative header_styles."""
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import HRFlowable, Paragraph, Spacer, Table, TableStyle

    body_reg, body_bold, body_ital, _ = body_quad
    head_reg, head_bold, _, _ = head_quad
    mono_reg, mono_bold, _, _ = mono_quad

    c_ink = colors.HexColor(profile.ink)
    c_prose = colors.HexColor(profile.prose)
    c_muted = colors.HexColor(profile.muted)
    c_accent = colors.HexColor(profile.accent)
    c_accent_text = colors.HexColor(profile.accent_text)
    c_rule = colors.HexColor(profile.rule)
    c_surface = colors.HexColor(profile.surface_bg)

    hs = profile.header_style
    out: list[Any] = []

    if hs == "book_titlepage":
        # Penguin Classic / Vintage Manuscript: kicker, title, italic byline, hairline rule
        if parsed.category:
            st_kicker = ParagraphStyle(
                "BookKicker",
                fontName=head_bold,
                fontSize=8.5,
                leading=12,
                textColor=c_accent_text,
                alignment=1,
                spaceBefore=4,
                spaceAfter=6,
            )
            spaced_cat = " ".join(list(parsed.category.upper()))
            out.append(Paragraph(xml_escape(spaced_cat), st_kicker))

        st_title = ParagraphStyle(
            "BookTitle",
            fontName=head_bold,
            fontSize=24,
            leading=29,
            textColor=c_ink,
            alignment=1,
            spaceAfter=6,
        )
        out.append(Paragraph(xml_escape(parsed.title), st_title))

        if parsed.subtitle:
            st_sub = ParagraphStyle(
                "BookSubtitle",
                fontName=body_ital,
                fontSize=11.5,
                leading=15,
                textColor=c_muted,
                alignment=1,
                spaceAfter=5,
            )
            out.append(Paragraph(xml_escape(parsed.subtitle), st_sub))

        by_bits = [b for b in (f"By {parsed.author}" if parsed.author else "", parsed.date) if b]
        st_by = ParagraphStyle(
            "BookByline",
            fontName=body_ital,
            fontSize=10,
            leading=14,
            textColor=c_muted,
            alignment=1,
            spaceAfter=12,
        )
        out.append(Paragraph(xml_escape("  ·  ".join(by_bits)), st_by))
        out.append(HRFlowable(width="100%", thickness=0.7, color=c_rule, spaceAfter=14))
        return out

    if hs == "masthead":
        paper_name = (
            parsed.publication
            or (f"The {parsed.domain} Chronicle" if parsed.domain else "The Local Broadsheet")
        ).upper()
        out.append(HRFlowable(width="100%", thickness=2.0, color=c_ink, spaceAfter=3))
        out.append(HRFlowable(width="100%", thickness=0.5, color=c_ink, spaceAfter=6))
        st_paper = ParagraphStyle(
            "MastPaper",
            fontName=head_bold,
            fontSize=20,
            leading=24,
            textColor=c_ink,
            alignment=1,
            spaceAfter=5,
        )
        out.append(Paragraph(xml_escape(paper_name), st_paper))

        st_meta = ParagraphStyle(
            "MastMeta",
            fontName=body_reg,
            fontSize=7.8,
            leading=11,
            textColor=c_muted,
            alignment=1,
            spaceAfter=4,
        )
        meta_strip = "   |   ".join(
            [
                parsed.issue_number or "ARCHIVE EDITION",
                parsed.date,
                (parsed.category or "FEATURE").upper(),
                profile.template_name.upper(),
            ]
        )
        out.append(HRFlowable(width="100%", thickness=0.5, color=c_ink, spaceAfter=3))
        out.append(Paragraph(xml_escape(meta_strip), st_meta))
        out.append(HRFlowable(width="100%", thickness=1.5, color=c_ink, spaceAfter=10))

        st_hl = ParagraphStyle(
            "MastHeadline",
            fontName=head_bold,
            fontSize=22,
            leading=26,
            textColor=c_ink,
            alignment=1,
            spaceAfter=4,
        )
        out.append(Paragraph(xml_escape(parsed.title), st_hl))
        if parsed.subtitle:
            st_deck = ParagraphStyle(
                "MastDeck",
                fontName=body_ital,
                fontSize=10.5,
                leading=14,
                textColor=c_muted,
                alignment=1,
                spaceAfter=8,
            )
            out.append(Paragraph(xml_escape(parsed.subtitle), st_deck))
        else:
            out.append(Spacer(1, 4))
        out.append(HRFlowable(width="100%", thickness=0.6, color=c_rule, spaceAfter=8))
        return out

    if hs == "magazine_hero":
        align = 1 if profile.header_centered else 0
        if parsed.category:
            st_kicker = ParagraphStyle(
                "MagKicker",
                fontName=head_bold,
                fontSize=8.5,
                leading=11,
                textColor=c_accent_text,
                alignment=align,
                spaceAfter=4,
            )
            out.append(Paragraph(xml_escape(parsed.category.upper()), st_kicker))
        st_title = ParagraphStyle(
            "MagTitle",
            fontName=head_bold,
            fontSize=23,
            leading=28,
            textColor=c_ink,
            alignment=align,
            spaceAfter=5,
        )
        out.append(Paragraph(xml_escape(parsed.title), st_title))
        if parsed.subtitle:
            st_deck = ParagraphStyle(
                "MagDeck",
                fontName=body_ital,
                fontSize=11.5,
                leading=15.5,
                textColor=c_muted,
                alignment=align,
                spaceAfter=7,
            )
            out.append(Paragraph(xml_escape(parsed.subtitle), st_deck))
        by_bits = [b for b in (f"By {parsed.author}" if parsed.author else "", parsed.date) if b]
        if by_bits:
            st_by = ParagraphStyle(
                "MagByline",
                fontName=head_reg,
                fontSize=8.8,
                leading=12,
                textColor=c_muted,
                alignment=align,
                spaceAfter=8,
            )
            out.append(Paragraph(xml_escape("  ·  ".join(by_bits)), st_by))
        rule_w = 2.0 if profile.brutalist_borders else 1.2
        rule_c = c_ink if profile.brutalist_borders else c_accent_text
        out.append(HRFlowable(width="100%", thickness=rule_w, color=rule_c, spaceAfter=12))
        return out

    if hs == "academic_abstract":
        align = 0 if profile.header_left_accent_bar else 1
        st_title = ParagraphStyle(
            "AcadTitle",
            fontName=head_bold,
            fontSize=18,
            leading=22,
            textColor=c_ink,
            alignment=align,
            spaceAfter=4,
        )
        st_auth = ParagraphStyle(
            "AcadAuth",
            fontName=body_reg,
            fontSize=10,
            leading=13.5,
            textColor=c_prose,
            alignment=align,
            spaceAfter=2,
        )
        st_date = ParagraphStyle(
            "AcadDate",
            fontName=body_ital,
            fontSize=8.5,
            leading=12,
            textColor=c_muted,
            alignment=align,
            spaceAfter=8,
        )
        head_items: list[Any] = [Paragraph(xml_escape(parsed.title), st_title)]
        if parsed.author:
            head_items.append(Paragraph(xml_escape(parsed.author), st_auth))
        meta_line = "  ·  ".join(p for p in (parsed.date, parsed.category, parsed.domain) if p)
        if meta_line:
            head_items.append(Paragraph(xml_escape(meta_line), st_date))

        if profile.header_left_accent_bar:
            bar_tbl = Table([[head_items]], colWidths=[avail_w])
            bar_tbl.setStyle(
                TableStyle(
                    [
                        ("LINEBEFORE", (0, 0), (0, -1), 3.5, c_accent),
                        ("LEFTPADDING", (0, 0), (-1, -1), 12),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ("TOPPADDING", (0, 0), (-1, -1), 2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ]
                )
            )
            out.append(bar_tbl)
            out.append(Spacer(1, 6))
        else:
            out.extend(head_items)

        abstract_text = parsed.abstract or parsed.subtitle
        if abstract_text:
            st_ab_lbl = ParagraphStyle(
                "AcadAbLbl",
                fontName=head_bold,
                fontSize=8.2,
                leading=11,
                textColor=c_accent_text,
                alignment=align,
                spaceAfter=3,
            )
            st_ab_body = ParagraphStyle(
                "AcadAbBody",
                fontName=body_ital,
                fontSize=9,
                leading=12.8,
                textColor=c_prose,
                alignment=4 if align == 1 else 0,
            )
            box_w = avail_w if profile.header_left_accent_bar else avail_w * 0.88
            ab_tbl = Table(
                [
                    [
                        [
                            Paragraph("ABSTRACT", st_ab_lbl),
                            Paragraph(xml_escape(abstract_text[:600]), st_ab_body),
                        ]
                    ]
                ],
                colWidths=[box_w],
            )
            ab_tbl.hAlign = "LEFT" if profile.header_left_accent_bar else "CENTER"
            ab_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), c_surface),
                        ("LINEABOVE", (0, 0), (-1, 0), 1.4, c_accent_text),
                        ("LINEBELOW", (0, -1), (-1, -1), 0.6, c_rule),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ]
                )
            )
            out.append(ab_tbl)
            out.append(Spacer(1, 10))
        else:
            out.append(HRFlowable(width="100%", thickness=0.7, color=c_rule, spaceAfter=10))
        return out

    if hs == "zine_banner":
        c_on_fill = colors.HexColor(profile.accent_on_fill)
        badges = [b for b in (parsed.category, parsed.date, parsed.issue_number, *parsed.tags) if b]
        st_tags = ParagraphStyle(
            "ZineTags",
            fontName=mono_bold,
            fontSize=7.8,
            leading=11,
            textColor=c_on_fill,
            spaceAfter=4,
        )
        st_title = ParagraphStyle(
            "ZineTitle",
            fontName=head_bold,
            fontSize=21,
            leading=24,
            textColor=c_on_fill,
            spaceAfter=4 if parsed.subtitle else 0,
        )
        st_sub = ParagraphStyle(
            "ZineSub",
            fontName=body_bold,
            fontSize=10,
            leading=13.5,
            textColor=c_on_fill,
        )
        banner_parts: list[Any] = []
        if badges:
            banner_parts.append(
                Paragraph(xml_escape("  //  ".join(b.upper() for b in badges[:4])), st_tags)
            )
        banner_parts.append(Paragraph(xml_escape(parsed.title.upper()), st_title))
        if parsed.subtitle:
            banner_parts.append(Paragraph(xml_escape(parsed.subtitle), st_sub))

        banner = Table([[banner_parts]], colWidths=[avail_w])
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), c_accent),
                    ("BOX", (0, 0), (-1, -1), 2.4, c_ink),
                    ("TOPPADDING", (0, 0), (-1, -1), 11),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
                    ("LEFTPADDING", (0, 0), (-1, -1), 13),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 13),
                ]
            )
        )
        out.append(banner)
        out.append(Spacer(1, 12))
        return out

    # Standard editorial header
    st_title = ParagraphStyle(
        "StdTitle",
        fontName=head_bold,
        fontSize=20,
        leading=25,
        textColor=c_ink,
        alignment=0,
        spaceAfter=4,
    )
    st_sub = ParagraphStyle(
        "StdSub",
        fontName=body_reg,
        fontSize=9,
        leading=12.5,
        textColor=c_muted,
        spaceAfter=10,
    )
    sub_bits: list[str] = []
    if parsed.subtitle:
        sub_bits.append(parsed.subtitle)
    if parsed.author:
        sub_bits.append(f"By {parsed.author}")
    if has_template:
        sub_bits.append(parsed.date)
    else:
        sub_bits.append(f"Exported {datetime.now(UTC).strftime('%B %d, %Y')}")
    out.append(Paragraph(xml_escape(parsed.title), st_title))
    out.append(Paragraph(xml_escape("  ·  ".join(sub_bits)), st_sub))
    out.append(HRFlowable(width="100%", thickness=1.2, color=c_accent_text, spaceAfter=10))
    return out


def export_pdf_doc(
    title: str,
    content: str,
    *,
    filename: str = "",
    template: MarkdownTemplateSpec | None = None,
    paper_tone: str | None = None,
    font_size_px: float | None = None,
    line_height: float | None = None,
) -> ExportedDocument:
    """Generate a template-typeset ReportLab PDF with columns, drop caps, and paper palettes."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        FrameBreak,
        HRFlowable,
        NextPageTemplate,
        PageBreak,
        PageTemplate,
        Paragraph,
        Preformatted,
        Spacer,
        Table,
        TableStyle,
    )

    title = _xml_safe(title)
    content = _xml_safe(content)

    profile = resolve_template_profile(
        template,
        paper_tone=paper_tone,
        font_size_px=font_size_px,
        line_height=line_height,
    )
    parsed = parse_document_frontmatter(
        content,
        fallback_title=title,
        strip_duplicate_h1=(profile.header_style != "standard"),
    )

    body_quad = get_reportlab_font_quad(profile.body_font_kind)
    head_quad = get_reportlab_font_quad(profile.heading_font_kind)
    mono_quad = get_reportlab_font_quad("mono")
    body_reg, body_bold, body_ital, _ = body_quad
    head_reg, head_bold, _, _ = head_quad
    mono_reg = mono_quad[0]

    c_page_bg = colors.HexColor(profile.page_bg)
    c_ink = colors.HexColor(profile.ink)
    c_prose = colors.HexColor(profile.prose)
    c_muted = colors.HexColor(profile.muted)
    c_rule = colors.HexColor(profile.rule)
    c_accent = colors.HexColor(profile.accent)
    c_accent_text = colors.HexColor(profile.accent_text)
    c_code_bg = colors.HexColor(profile.code_bg)
    c_quote_bg = colors.HexColor(profile.quote_bg)
    c_tbl_hdr = colors.HexColor(profile.table_header_bg)
    c_tbl_hdr_fg = colors.HexColor(profile.table_header_fg)
    c_tbl_zebra = colors.HexColor(profile.table_zebra_bg)

    page_w, page_h = A4
    margin = profile.margin_in * inch
    top_margin = margin + (0.22 * inch if profile.running_header else 0.0)
    bottom_margin = margin + 0.08 * inch
    avail_w = page_w - 2 * margin
    avail_h = page_h - top_margin - bottom_margin

    inline_kwargs = {
        "bold_font": body_bold,
        "italic_font": body_ital,
        "mono_font": mono_reg,
        "accent_color": profile.accent_text,
        "highlight_bg": "#FEF08A" if not profile.is_dark else "#4C1D95",
        "highlight_fg": "#111318" if not profile.is_dark else "#F8FAFC",
    }

    base_pt = profile.body_size_pt
    body_leading = round(base_pt * profile.line_height, 2)
    justify_body = profile.columns >= 2 or profile.header_style == "book_titlepage"

    st_body = ParagraphStyle(
        "DocBody",
        fontName=body_reg,
        fontSize=base_pt,
        leading=body_leading,
        textColor=c_prose,
        alignment=4 if justify_body else 0,
        spaceAfter=5.0 if profile.indent_paragraphs else 6.5,
    )
    st_body_indent = ParagraphStyle(
        "DocBodyIndent",
        parent=st_body,
        firstLineIndent=16,
    )
    st_h1 = ParagraphStyle(
        "DocH1",
        fontName=head_bold,
        fontSize=base_pt + 5.2,
        leading=(base_pt + 5.2) * 1.28,
        textColor=c_ink,
        spaceBefore=14,
        spaceAfter=5,
        keepWithNext=True,
    )
    st_h2 = ParagraphStyle(
        "DocH2",
        fontName=head_bold,
        fontSize=base_pt + 2.8,
        leading=(base_pt + 2.8) * 1.3,
        textColor=c_ink if profile.header_style == "book_titlepage" else c_accent_text,
        spaceBefore=12,
        spaceAfter=4,
        keepWithNext=True,
    )
    st_h3 = ParagraphStyle(
        "DocH3",
        fontName=head_bold,
        fontSize=base_pt + 1.2,
        leading=(base_pt + 1.2) * 1.3,
        textColor=c_ink,
        spaceBefore=9,
        spaceAfter=3,
        keepWithNext=True,
    )
    st_bullet = ParagraphStyle(
        "DocBullet",
        parent=st_body,
        alignment=0,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=3.5,
    )
    st_quote = ParagraphStyle(
        "DocQuote",
        parent=st_body,
        alignment=0,
        fontName=body_ital,
        textColor=c_muted,
        spaceAfter=0,
    )
    st_pull_quote = ParagraphStyle(
        "DocPullQuote",
        fontName=body_ital,
        fontSize=base_pt + 2.0,
        leading=(base_pt + 2.0) * 1.38,
        textColor=c_ink,
        alignment=1,
        leftIndent=8,
        rightIndent=8,
        spaceBefore=4,
        spaceAfter=4,
    )
    st_code = ParagraphStyle(
        "DocCode",
        fontName=mono_reg,
        fontSize=max(7.5, base_pt - 1.8),
        leading=max(10.0, (base_pt - 1.8) * 1.32),
        textColor=c_ink,
    )
    st_th = ParagraphStyle(
        "DocTH",
        fontName=head_bold,
        fontSize=max(7.8, base_pt - 1.2),
        leading=max(10.5, (base_pt - 1.2) * 1.3),
        textColor=c_tbl_hdr_fg,
        spaceAfter=0,
    )
    st_td = ParagraphStyle(
        "DocTD",
        fontName=body_reg,
        fontSize=max(7.8, base_pt - 1.2),
        leading=max(10.5, (base_pt - 1.2) * 1.3),
        textColor=c_prose,
        spaceAfter=0,
    )

    # 1. Build full-width publication header flowables
    header_flowables = _build_pdf_header_flowables(
        parsed,
        profile,
        head_quad=head_quad,
        body_quad=body_quad,
        mono_quad=mono_quad,
        avail_w=avail_w,
        has_template=(template is not None),
    )

    # Measure exact vertical height needed by Page 1 full-width header (for multi-column layouts)
    header_block_h = 0.0
    for f in header_flowables:
        _, fh = f.wrap(avail_w, avail_h)
        sb = getattr(f, "spaceBefore", 0) or 0
        sa = getattr(f, "spaceAfter", 0) or 0
        header_block_h += fh + sb + sa
    header_frame_h = min(avail_h * 0.56, max(48.0, header_block_h + 10.0))

    col_gap = 16.0 if profile.columns == 2 else 12.0
    col_w_body = (
        avail_w
        if profile.columns == 1
        else (avail_w - col_gap * (profile.columns - 1)) / profile.columns
    )

    # 2. Build body flowables
    body_story: list[Any] = []
    blocks = _parse_markdown_blocks(parsed.body_markdown)
    counters = _SectionCounter(profile.section_counters)
    seen_any_block = False
    need_drop_cap = profile.drop_cap
    prev_was_para = False

    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = min(int(blk["level"]), 3)
            if profile.chapter_breaks and lvl == 1 and seen_any_block:
                body_story.append(PageBreak())
                if profile.drop_cap:
                    need_drop_cap = True
            seen_any_block = True
            prev_was_para = False

            heading_txt = counters.format_heading(lvl, blk["text"].replace("**", ""))
            if lvl == 2 and profile.h2_uppercase:
                heading_txt = heading_txt.upper()
            rendered_h = _md_inline_to_reportlab(heading_txt, **inline_kwargs)
            if lvl == 2 and profile.h2_underline:
                rendered_h = f"<u>{rendered_h}</u>"

            st = st_h1 if lvl == 1 else (st_h2 if lvl == 2 else st_h3)
            body_story.append(Paragraph(rendered_h, st))
            if lvl == 2 and profile.h2_bottom_rule:
                body_story.append(
                    HRFlowable(width="100%", thickness=0.6, color=c_rule, spaceAfter=5)
                )
        elif btype == "hr":
            seen_any_block = True
            prev_was_para = False
            if profile.ornamental_hr:
                orn_font, orn_txt = render_ornament_for_reportlab(profile.ornamental_hr, head_reg)
                st_orn = ParagraphStyle(
                    "OrnHR",
                    fontName=orn_font,
                    fontSize=11,
                    leading=15,
                    textColor=c_accent_text,
                    alignment=1,
                    spaceBefore=7,
                    spaceAfter=7,
                )
                body_story.append(Paragraph(xml_escape(orn_txt), st_orn))
            else:
                body_story.append(
                    HRFlowable(
                        width="100%", thickness=0.6, color=c_rule, spaceBefore=6, spaceAfter=6
                    )
                )
        elif btype == "task":
            seen_any_block = True
            prev_was_para = False
            mark = "[x]" if blk["checked"] else "[ ]"
            body_story.append(
                Paragraph(
                    f'<font name="{mono_reg}" color="{profile.accent_text}">{mark}</font> '
                    f"{_md_inline_to_reportlab(blk['text'], **inline_kwargs)}",
                    st_bullet,
                )
            )
        elif btype == "bullet":
            seen_any_block = True
            prev_was_para = False
            body_story.append(
                Paragraph(
                    f"• {_md_inline_to_reportlab(blk['text'], **inline_kwargs)}",
                    st_bullet,
                )
            )
        elif btype == "numbered":
            seen_any_block = True
            prev_was_para = False
            body_story.append(
                Paragraph(
                    f"{blk['num']}. {_md_inline_to_reportlab(blk['text'], **inline_kwargs)}",
                    st_bullet,
                )
            )
        elif btype == "callout":
            seen_any_block = True
            prev_was_para = False
            st_cl_hdr = ParagraphStyle(
                "CalloutHdr",
                fontName=head_bold,
                fontSize=base_pt - 0.3,
                leading=(base_pt - 0.3) * 1.35,
                textColor=c_accent_text,
                spaceAfter=2,
            )
            cl_items: list[Any] = [Paragraph(xml_escape(blk["title"]), st_cl_hdr)]
            if blk["text"]:
                cl_items.append(
                    Paragraph(_md_inline_to_reportlab(blk["text"], **inline_kwargs), st_body)
                )
            cl_tbl = Table([[cl_items]], colWidths=[col_w_body])
            cl_style = [
                ("BACKGROUND", (0, 0), (-1, -1), c_quote_bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, c_accent),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
            if profile.brutalist_borders:
                cl_style.append(("BOX", (0, 0), (-1, -1), 1.6, c_ink))
            cl_tbl.setStyle(TableStyle(cl_style))
            body_story.append(cl_tbl)
            body_story.append(Spacer(1, 6))
        elif btype == "quote":
            seen_any_block = True
            prev_was_para = False
            if profile.pull_quotes:
                body_story.append(
                    HRFlowable(
                        width="55%",
                        thickness=1.2,
                        color=c_accent_text,
                        spaceBefore=6,
                        spaceAfter=4,
                    )
                )
                body_story.append(
                    Paragraph(
                        f"“{_md_inline_to_reportlab(blk['text'], **inline_kwargs)}”",
                        st_pull_quote,
                    )
                )
                body_story.append(
                    HRFlowable(
                        width="55%",
                        thickness=1.2,
                        color=c_accent_text,
                        spaceBefore=4,
                        spaceAfter=8,
                    )
                )
            else:
                q_tbl = Table(
                    [[Paragraph(_md_inline_to_reportlab(blk["text"], **inline_kwargs), st_quote)]],
                    colWidths=[col_w_body],
                )
                q_tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, -1), c_quote_bg),
                            ("LINEBEFORE", (0, 0), (0, -1), 2.4, c_accent_text),
                            ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                            ("LEFTPADDING", (0, 0), (-1, -1), 10),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ]
                    )
                )
                body_story.append(q_tbl)
                body_story.append(Spacer(1, 6))
        elif btype == "code":
            seen_any_block = True
            prev_was_para = False
            code_tbl = Table(
                [[Preformatted(blk["text"][:6000], st_code)]],
                colWidths=[col_w_body],
            )
            code_style = [
                ("BACKGROUND", (0, 0), (-1, -1), c_code_bg),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
            if profile.brutalist_borders:
                code_style.append(("BOX", (0, 0), (-1, -1), 1.6, c_ink))
            else:
                code_style.append(("LINEBEFORE", (0, 0), (0, -1), 2.0, c_accent_text))
            code_tbl.setStyle(TableStyle(code_style))
            body_story.append(code_tbl)
            body_story.append(Spacer(1, 7))
        elif btype == "table":
            rows = blk["rows"]
            if not rows:
                continue
            seen_any_block = True
            prev_was_para = False
            ncols = max(len(r) for r in rows)
            tbl_col_w = [col_w_body / ncols] * ncols
            rl_rows: list[list[Any]] = []
            for r_idx, row_vals in enumerate(rows):
                st_cell = st_th if r_idx == 0 else st_td
                rl_rows.append(
                    [
                        Paragraph(
                            _md_inline_to_reportlab(
                                row_vals[c_i] if c_i < len(row_vals) else "",
                                **inline_kwargs,
                            ),
                            st_cell,
                        )
                        for c_i in range(ncols)
                    ]
                )
            t = Table(rl_rows, colWidths=tbl_col_w, repeatRows=1)
            t_style = [
                ("BACKGROUND", (0, 0), (-1, 0), c_tbl_hdr),
                ("GRID", (0, 0), (-1, -1), 0.5, c_ink if profile.brutalist_borders else c_rule),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
            for r_idx in range(2, len(rl_rows), 2):
                t_style.append(("BACKGROUND", (0, r_idx), (-1, r_idx), c_tbl_zebra))
            t.setStyle(TableStyle(t_style))
            body_story.append(t)
            body_story.append(Spacer(1, 8))
        else:
            seen_any_block = True
            txt = blk["text"]
            if need_drop_cap and len(txt) >= 24 and txt[0].isalpha():
                need_drop_cap = False
                body_story.append(
                    _make_drop_cap_flowable(
                        txt,
                        body_style=st_body,
                        cap_font=head_bold,
                        cap_color=c_ink,
                        inline_kwargs=inline_kwargs,
                    )
                )
            else:
                st_p = st_body_indent if (profile.indent_paragraphs and prev_was_para) else st_body
                body_story.append(Paragraph(_md_inline_to_reportlab(txt, **inline_kwargs), st_p))
            prev_was_para = True

    # 3. Assemble BaseDocTemplate with 1-, 2-, or 3-column PageTemplates + page canvas chrome
    def _draw_page_chrome(canvas_obj: Any, doc_obj: Any, *, is_first: bool) -> None:
        canvas_obj.saveState()
        # Full-bleed paper background (cream sepia, obsidian dark, midnight, or clean white)
        if profile.page_bg.upper() != "#FFFFFF":
            canvas_obj.setFillColor(c_page_bg)
            canvas_obj.rect(0, 0, page_w, page_h, stroke=0, fill=1)

        # Top running header (matches Penguin Classic / Academic / Broadsheet / Technical Manual)
        if profile.running_header and (not is_first or profile.header_style == "book_titlepage"):
            hdr_bits = [b.upper() for b in (parsed.author, parsed.title[:54]) if b]
            if hdr_bits:
                canvas_obj.setFont(body_reg, 7.6)
                canvas_obj.setFillColor(c_muted)
                hdr_y = page_h - margin + 6
                canvas_obj.drawCentredString(page_w / 2.0, hdr_y, "   ·   ".join(hdr_bits))
                canvas_obj.setStrokeColor(c_rule)
                canvas_obj.setLineWidth(0.5)
                canvas_obj.line(margin, hdr_y - 6, page_w - margin, hdr_y - 6)

        # Hairline vertical column dividers for 3-column Broadsheet newspaper aesthetic
        if profile.columns >= 2 and profile.header_style == "masthead":
            canvas_obj.setStrokeColor(c_rule)
            canvas_obj.setLineWidth(0.5)
            col_top = (
                (page_h - top_margin - header_frame_h - 4) if is_first else (page_h - top_margin)
            )
            col_bot = bottom_margin
            if col_top > col_bot + 24:
                for c_idx in range(1, profile.columns):
                    x_div = margin + c_idx * col_w_body + (c_idx - 0.5) * col_gap
                    canvas_obj.line(x_div, col_bot, x_div, col_top)

        # Bottom colophon / page footer
        canvas_obj.setFont(body_reg, 8)
        canvas_obj.setFillColor(c_muted)
        foot_y = max(0.38 * inch, bottom_margin - 20)
        if template is not None:
            left_foot = f"Typeset in {profile.template_name}"
            if parsed.author:
                left_foot += f" · {parsed.author[:36]}"
        else:
            left_foot = parsed.title[:70]
        canvas_obj.drawString(margin, foot_y, left_foot)
        canvas_obj.drawRightString(page_w - margin, foot_y, f"Page {doc_obj.page}")
        canvas_obj.restoreState()

    buf = io.BytesIO()
    doc = BaseDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=top_margin,
        bottomMargin=bottom_margin,
        title=parsed.title,
        author=parsed.author,
    )

    if profile.columns == 1:
        main_frame = Frame(
            margin,
            bottom_margin,
            avail_w,
            avail_h,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        doc.addPageTemplates(
            [
                PageTemplate(
                    id="First",
                    frames=[main_frame],
                    onPage=lambda c, d: _draw_page_chrome(c, d, is_first=True),
                ),
                PageTemplate(
                    id="Later",
                    frames=[
                        Frame(
                            margin,
                            bottom_margin,
                            avail_w,
                            avail_h,
                            leftPadding=0,
                            rightPadding=0,
                            topPadding=0,
                            bottomPadding=0,
                        )
                    ],
                    onPage=lambda c, d: _draw_page_chrome(c, d, is_first=False),
                ),
            ]
        )
        story: list[Any] = [NextPageTemplate("Later"), *header_flowables, *body_story]
    else:
        # Page 1: Full-width header frame on top + N equal body columns below
        body_p1_h = max(120.0, avail_h - header_frame_h - 6.0)
        hdr_frame = Frame(
            margin,
            bottom_margin + body_p1_h + 6.0,
            avail_w,
            header_frame_h,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        p1_col_frames = [
            Frame(
                margin + idx * (col_w_body + col_gap),
                bottom_margin,
                col_w_body,
                body_p1_h,
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            )
            for idx in range(profile.columns)
        ]
        later_col_frames = [
            Frame(
                margin + idx * (col_w_body + col_gap),
                bottom_margin,
                col_w_body,
                avail_h,
                leftPadding=0,
                rightPadding=0,
                topPadding=0,
                bottomPadding=0,
            )
            for idx in range(profile.columns)
        ]
        doc.addPageTemplates(
            [
                PageTemplate(
                    id="First",
                    frames=[hdr_frame, *p1_col_frames],
                    onPage=lambda c, d: _draw_page_chrome(c, d, is_first=True),
                ),
                PageTemplate(
                    id="Later",
                    frames=later_col_frames,
                    onPage=lambda c, d: _draw_page_chrome(c, d, is_first=False),
                ),
            ]
        )
        story = [*header_flowables, NextPageTemplate("Later"), FrameBreak(), *body_story]

    doc.build(story)
    raw_pdf = buf.getvalue()
    from pypdf import PdfReader

    page_count = len(PdfReader(io.BytesIO(raw_pdf)).pages)
    out_name = _ensure_ext(filename, "pdf", parsed.title)
    tpl_tag = f" · {profile.template_name}" if template is not None else ""
    return ExportedDocument(
        filename=out_name,
        mime_type="application/pdf",
        file_format="pdf",
        content_bytes=raw_pdf,
        summary=f"PDF{tpl_tag} · {page_count} page{'s' if page_count != 1 else ''}",
        extracted_text=parsed.body_markdown[:12_000],
    )


# ---------------------------------------------------------------------------
# 5. Refined Markdown, CSV, JSON, and Plain Text Exporters
# ---------------------------------------------------------------------------


def export_markdown_md(
    title: str,
    content: str,
    *,
    filename: str = "",
    template: MarkdownTemplateSpec | None = None,
    paper_tone: str | None = None,
) -> ExportedDocument:
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    parsed = parse_document_frontmatter(content, fallback_title=title)
    clean_title = parsed.title

    # Merge existing YAML frontmatter cleanly instead of double-wrapping a second --- block!
    fm_lines: list[str] = [f"title: {json.dumps(clean_title)}"]
    skip_keys = {"title", "exported_at", "template", "paper_tone"}
    for key, val in parsed.raw_frontmatter.items():
        if key in skip_keys or val is None or val == "":
            continue
        if isinstance(val, list):
            fm_lines.append(f"{key}: [{', '.join(str(v) for v in val)}]")
        else:
            fm_lines.append(f"{key}: {json.dumps(str(val))}")
    if template is not None:
        fm_lines.append(f"template: {json.dumps(template.id)}")
    if paper_tone:
        fm_lines.append(f"paper_tone: {json.dumps(paper_tone)}")
    fm_lines.append(f"exported_at: {now_iso}")

    md = "---\n" + "\n".join(fm_lines) + "\n---\n\n" + parsed.body_markdown + "\n"
    raw = md.encode("utf-8")
    return ExportedDocument(
        filename=_ensure_ext(filename, "md", clean_title),
        mime_type="text/markdown; charset=utf-8",
        file_format="md",
        content_bytes=raw,
        summary=f"Markdown · {len(md.splitlines())} lines",
        extracted_text=md[:12_000],
    )


def export_csv_file(
    filename: str, data_or_markdown: str, *, title: str = "export"
) -> ExportedDocument:
    clean_input = data_or_markdown
    if clean_input.lstrip().startswith("---"):
        clean_input = parse_document_frontmatter(clean_input, fallback_title=title).body_markdown
    sheets = extract_sheets_data(clean_input, default_sheet=title)
    if not sheets:
        raise ValueError("Could not extract tabular data for CSV export.")
    _, rows = sheets[0]
    sio = io.StringIO()
    writer = csv.writer(sio)
    for row in rows:
        writer.writerow(["" if v is None else str(v) for v in row])
    raw = sio.getvalue().encode("utf-8-sig")
    return ExportedDocument(
        filename=_ensure_ext(filename, "csv", title),
        mime_type="text/csv; charset=utf-8",
        file_format="csv",
        content_bytes=raw,
        summary=f"CSV · {len(rows)} rows",
        extracted_text=sio.getvalue()[:12_000],
    )


def export_json_doc(
    title: str,
    content: str,
    *,
    filename: str = "",
    template: MarkdownTemplateSpec | None = None,
) -> ExportedDocument:
    parsed = parse_document_frontmatter(content, fallback_title=title)
    clean_title = parsed.title
    sections = [
        {"heading": h, "content": b} for h, b in _parse_markdown_sections(parsed.body_markdown)
    ]
    tables = [
        {"title": name, "rows": rows}
        for name, rows in extract_markdown_tables(parsed.body_markdown)
    ]
    payload: dict[str, Any] = {
        "title": clean_title,
        "exported_at": datetime.now(UTC).isoformat(),
        "metadata": parsed.raw_frontmatter,
        "template": template.id if template is not None else None,
        "sections": sections,
        "tables": tables,
        "markdown": parsed.body_markdown,
    }
    encoded = json.dumps(payload, indent=2, ensure_ascii=False)
    return ExportedDocument(
        filename=_ensure_ext(filename, "json", clean_title),
        mime_type="application/json; charset=utf-8",
        file_format="json",
        content_bytes=encoded.encode("utf-8"),
        summary=f"JSON · {len(sections)} sections · {len(tables)} tables",
        extracted_text=encoded[:12_000],
    )


def export_plain_txt(
    title: str,
    content: str,
    *,
    filename: str = "",
    template: MarkdownTemplateSpec | None = None,
) -> ExportedDocument:
    profile = resolve_template_profile(template)
    parsed = parse_document_frontmatter(content, fallback_title=title)
    clean_title = parsed.title
    lines: list[str] = [clean_title, "=" * min(len(clean_title), 60)]
    meta_bits = [b for b in (parsed.subtitle, parsed.author, parsed.date) if b]
    if meta_bits:
        lines.append(" · ".join(meta_bits))
    lines.append("")

    counters = _SectionCounter(profile.section_counters)
    for blk in _parse_markdown_blocks(parsed.body_markdown):
        btype = blk["type"]
        if btype == "heading":
            txt = counters.format_heading(
                int(blk["level"]), blk["text"].replace("**", "").replace("`", "")
            )
            lines.extend(["", txt.upper() if blk["level"] == 1 else txt, "-" * min(len(txt), 40)])
        elif btype == "hr":
            lines.extend(["", profile.ornamental_hr or "---", ""])
        elif btype == "task":
            mark = "[x]" if blk["checked"] else "[ ]"
            lines.append(f"  {mark} {blk['text'].replace('**', '').replace('`', '')}")
        elif btype == "bullet":
            lines.append(f"  - {blk['text'].replace('**', '').replace('`', '')}")
        elif btype == "numbered":
            lines.append(f"  {blk['num']}. {blk['text'].replace('**', '').replace('`', '')}")
        elif btype == "callout":
            lines.append(f"  [{blk['title']}] {blk['text']}")
            lines.append("")
        elif btype == "table":
            for r in blk["rows"]:
                lines.append("  | " + " | ".join(c.replace("**", "") for c in r) + " |")
            lines.append("")
        else:
            lines.append(blk["text"].replace("**", "").replace("`", ""))
            lines.append("")
    out_txt = "\n".join(lines).strip() + "\n"
    return ExportedDocument(
        filename=_ensure_ext(filename, "txt", clean_title),
        mime_type="text/plain; charset=utf-8",
        file_format="txt",
        content_bytes=out_txt.encode("utf-8"),
        summary=f"Text · {len(out_txt.splitlines())} lines",
        extracted_text=out_txt[:12_000],
    )


def export_document_by_format(
    *,
    fmt: ExportFormat,
    title: str,
    content: str,
    filename: str = "",
    data_json: str | None = None,
    slides_content: str | None = None,
    theme: Literal["dark", "light"] = "dark",
    template: MarkdownTemplateSpec | None = None,
    paper_tone: str | None = None,
    font_size_px: float | None = None,
    line_height: float | None = None,
) -> ExportedDocument:
    """Dispatch template-aware refined export for any supported document format."""
    if fmt == "docx":
        return export_word_docx(
            title=title,
            content=content,
            filename=filename,
            template=template,
            paper_tone=paper_tone,
            font_size_px=font_size_px,
            line_height=line_height,
        )
    if fmt == "xlsx":
        return export_excel_xlsx(
            filename=filename or _safe_stem(title),
            data_or_markdown=data_json or content,
            default_sheet=title[:31] or "Sheet1",
            template=template,
            paper_tone=paper_tone,
        )
    if fmt == "pptx":
        return export_pptx_deck(
            filename=filename or _safe_stem(title),
            title=title,
            slides_content=slides_content or content,
            theme=theme,
            template=template,
            paper_tone=paper_tone,
        )
    if fmt == "pdf":
        return export_pdf_doc(
            title=title,
            content=content,
            filename=filename,
            template=template,
            paper_tone=paper_tone,
            font_size_px=font_size_px,
            line_height=line_height,
        )
    if fmt == "md":
        return export_markdown_md(
            title=title,
            content=content,
            filename=filename,
            template=template,
            paper_tone=paper_tone,
        )
    if fmt == "csv":
        return export_csv_file(
            filename=filename or _safe_stem(title),
            data_or_markdown=data_json or content,
            title=title,
        )
    if fmt == "json":
        return export_json_doc(
            title=title,
            content=content,
            filename=filename,
            template=template,
        )
    if fmt == "txt":
        return export_plain_txt(
            title=title,
            content=content,
            filename=filename,
            template=template,
        )
    raise ValueError(f"Unsupported export format: {fmt}")
