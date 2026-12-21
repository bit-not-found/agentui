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

ExportFormat = Literal["docx", "xlsx", "pptx", "pdf", "md", "csv", "json", "txt"]

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_INLINE_MD_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)")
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

        # Horizontal rule
        if re.match(r"^[-*_]{3,}$", stripped):
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = min(len(hm.group(1)), 3)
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

        # Blockquote
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            blocks.append({"type": "quote", "text": " ".join(q_lines)})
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


# ---------------------------------------------------------------------------
# 1. Refined Word (.docx) Exporter
# ---------------------------------------------------------------------------


def _add_inline_runs_docx(paragraph: Any, text: str) -> None:
    from docx.shared import Pt, RGBColor

    for token in _INLINE_MD_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        else:
            paragraph.add_run(token)


def _set_cell_shading(cell: Any, hex_fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def export_word_docx(title: str, content: str, *, filename: str = "") -> ExportedDocument:
    """Generate a publication-styled Word (.docx) file from Markdown content."""
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.shared import Inches, Pt, RGBColor

    title = _xml_safe(title)
    content = _xml_safe(content)

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)
        footer_p = sec.footer.paragraphs[0]
        footer_run = footer_p.add_run(
            f"{title} · Generated {datetime.now(UTC).strftime('%Y-%m-%d')}"
        )
        footer_run.font.size = Pt(8.5)
        footer_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Title block
    t_para = doc.add_paragraph()
    t_para.paragraph_format.space_after = Pt(4)
    t_run = t_para.add_run(title.strip() or "Document")
    t_run.bold = True
    t_run.font.size = Pt(22)
    t_run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(14)
    sub_run = sub_p.add_run(f"Exported {datetime.now(UTC).strftime('%B %d, %Y')}")
    sub_run.font.size = Pt(9.5)
    sub_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    blocks = _parse_markdown_blocks(content)
    table_count = 0
    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = int(blk["level"])
            h = doc.add_heading(level=lvl)
            h.paragraph_format.space_before = Pt(12 if lvl == 1 else 9)
            h.paragraph_format.space_after = Pt(4)
            run = h.add_run(blk["text"].replace("**", ""))
            run.font.color.rgb = (
                RGBColor(0x0F, 0x17, 0x2A) if lvl == 1 else RGBColor(0x1E, 0x3A, 0x5F)
            )
        elif btype == "bullet":
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs_docx(p, blk["text"])
        elif btype == "numbered":
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(3)
            _add_inline_runs_docx(p, blk["text"])
        elif btype == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(blk["text"])
            r.italic = True
            r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        elif btype == "code":
            tbl = doc.add_table(rows=1, cols=1)
            cell = tbl.cell(0, 0)
            _set_cell_shading(cell, "F1F5F9")
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(4)
            cp.paragraph_format.space_after = Pt(4)
            cr = cp.add_run(blk["text"])
            cr.font.name = "Consolas"
            cr.font.size = Pt(9)
            cr.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif btype == "table":
            rows = blk["rows"]
            if not rows:
                continue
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
                        _set_cell_shading(cell, "1E293B")
                        r = cp.add_run(val.replace("**", ""))
                        r.bold = True
                        r.font.size = Pt(10)
                        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    else:
                        if r_idx % 2 == 0:
                            _set_cell_shading(cell, "F8FAFC")
                        _add_inline_runs_docx(cp, val)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            _add_inline_runs_docx(p, blk["text"])

    buf = io.BytesIO()
    doc.save(buf)
    out_name = _ensure_ext(filename, "docx", title)
    summary = f"Word · {len(blocks)} blocks" + (
        f" · {table_count} table{'s' if table_count != 1 else ''}" if table_count else ""
    )
    return ExportedDocument(
        filename=out_name,
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        file_format="docx",
        content_bytes=buf.getvalue(),
        summary=summary,
        extracted_text=content[:12_000],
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
    filename: str, data_or_markdown: str, *, default_sheet: str = "Sheet1"
) -> ExportedDocument:
    """Generate a styled multi-sheet Excel (.xlsx) workbook with auto-fixed table extraction."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    data_or_markdown = _xml_safe(data_or_markdown)
    default_sheet = _xml_safe(default_sheet)

    sheets = extract_sheets_data(data_or_markdown, default_sheet=default_sheet)
    if not sheets:
        raise ValueError("Could not find valid table or structured data for Excel export.")

    wb = Workbook()
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10.5, color="1E293B")
    thin_side = Side(style="thin", color="CBD5E1")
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
) -> ExportedDocument:
    """Generate a modern 16:9 PowerPoint (.pptx) presentation from JSON or Markdown/text."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    title = _xml_safe(title)
    slides_content = _xml_safe(slides_content)

    slides = parse_slides_from_text(slides_content)
    if not slides:
        raise ValueError("No valid slides found in input for PowerPoint export.")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    if theme == "light":
        bg_rgb = RGBColor(0xF8, 0xFA, 0xFC)
        title_rgb = RGBColor(0x0F, 0x17, 0x2A)
        body_rgb = RGBColor(0x33, 0x41, 0x55)
        muted_rgb = RGBColor(0x64, 0x74, 0x8B)
        accent_rgb = RGBColor(0x25, 0x63, 0xEB)
    else:
        bg_rgb = RGBColor(0x0F, 0x11, 0x17)
        title_rgb = RGBColor(0xF8, 0xFA, 0xFC)
        body_rgb = RGBColor(0xCB, 0xD5, 0xE1)
        muted_rgb = RGBColor(0x94, 0xA3, 0xB8)
        accent_rgb = RGBColor(0x60, 0xA5, 0xFA)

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

    tb = cover.shapes.add_textbox(Inches(0.85), Inches(2.5), Inches(11.6), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p_title = tf.paragraphs[0]
    p_title.text = title.strip() or "Presentation"
    p_title.font.name = "Calibri"
    p_title.font.size = Pt(42)
    p_title.font.bold = True
    p_title.font.color.rgb = title_rgb

    p_sub = tf.add_paragraph()
    p_sub.text = f"{len(slides)} Slides · {datetime.now(UTC).strftime('%B %d, %Y')}"
    p_sub.space_before = Pt(14)
    p_sub.font.name = "Calibri"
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
        tp.font.name = "Calibri"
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
                        p.font.name = "Calibri"
                        p.font.size = Pt(14 if r_i == 0 else 13)
                        p.font.bold = r_i == 0
                        p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r_i == 0 else body_rgb
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = (
                        RGBColor(0x1E, 0x29, 0x3B)
                        if r_i == 0
                        else (
                            RGBColor(0x18, 0x1C, 0x26)
                            if theme == "dark"
                            else RGBColor(0xFF, 0xFF, 0xFF)
                        )
                    )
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
                p.font.name = "Calibri"
                p.font.size = Pt(18 if len(bullet_lines) <= 6 else 15)
                p.font.color.rgb = body_rgb

        # Footer slide number
        foot = sl.shapes.add_textbox(Inches(0.75), Inches(6.95), Inches(11.8), Inches(0.35))
        fp = foot.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.RIGHT
        fp.text = f"{title[:48]}  |  {idx + 1} / {len(slides) + 1}"
        fp.font.name = "Calibri"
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
        extracted_text=slides_content[:12_000],
    )


# ---------------------------------------------------------------------------
# 4. Refined PDF (.pdf) Exporter (ReportLab typographic layout + styled tables)
# ---------------------------------------------------------------------------


def _md_inline_to_reportlab(text: str) -> str:
    """Safely convert inline Markdown (`**bold**`, `*italic*`, `` `code` ``) to ReportLab XML."""
    parts: list[str] = []
    for token in _INLINE_MD_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            parts.append(f"<b>{xml_escape(token[2:-2])}</b>")
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            parts.append(f'<font name="Courier" color="#1D4ED8">{xml_escape(token[1:-1])}</font>')
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            parts.append(f"<i>{xml_escape(token[1:-1])}</i>")
        else:
            parts.append(xml_escape(token))
    return "".join(parts)


def export_pdf_doc(title: str, content: str, *, filename: str = "") -> ExportedDocument:
    """Generate a crisp, print-ready ReportLab PDF with tables, code blocks, and page footers."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    title = _xml_safe(title)
    content = _xml_safe(content)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=title.strip() or "Document",
    )

    styles = getSampleStyleSheet()
    st_title = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#0F172A"),
        alignment=0,
        spaceAfter=4,
    )
    st_sub = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=10,
    )
    st_h1 = ParagraphStyle(
        "DocH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14.5,
        leading=19,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=5,
    )
    st_h2 = ParagraphStyle(
        "DocH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1E3A5F"),
        spaceBefore=10,
        spaceAfter=4,
    )
    st_h3 = ParagraphStyle(
        "DocH3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#334155"),
        spaceBefore=8,
        spaceAfter=3,
    )
    st_body = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    st_bullet = ParagraphStyle(
        "DocBullet",
        parent=st_body,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=3.5,
    )
    st_quote = ParagraphStyle(
        "DocQuote",
        parent=st_body,
        leftIndent=16,
        textColor=colors.HexColor("#475569"),
        fontName="Helvetica-Oblique",
    )
    st_code = ParagraphStyle(
        "DocCode",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#0F172A"),
        backColor=colors.HexColor("#F1F5F9"),
        leftIndent=6,
        rightIndent=6,
        spaceBefore=4,
        spaceAfter=6,
    )
    st_th = ParagraphStyle(
        "DocTH",
        parent=st_body,
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=colors.white,
        spaceAfter=0,
    )
    st_td = ParagraphStyle(
        "DocTD",
        parent=st_body,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=0,
    )

    story: list[Any] = [
        Paragraph(xml_escape(title.strip() or "Document"), st_title),
        Paragraph(f"Exported {datetime.now(UTC).strftime('%B %d, %Y')}", st_sub),
        HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#2563EB"), spaceAfter=10),
    ]

    blocks = _parse_markdown_blocks(content)
    avail_w = A4[0] - 1.5 * inch
    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            lvl = int(blk["level"])
            st = st_h1 if lvl == 1 else (st_h2 if lvl == 2 else st_h3)
            story.append(Paragraph(_md_inline_to_reportlab(blk["text"]), st))
        elif btype == "bullet":
            story.append(Paragraph(f"• {_md_inline_to_reportlab(blk['text'])}", st_bullet))
        elif btype == "numbered":
            story.append(
                Paragraph(f"{blk['num']}. {_md_inline_to_reportlab(blk['text'])}", st_bullet)
            )
        elif btype == "quote":
            story.append(Paragraph(_md_inline_to_reportlab(blk["text"]), st_quote))
        elif btype == "code":
            story.append(Preformatted(blk["text"][:6000], st_code))
        elif btype == "table":
            rows = blk["rows"]
            if not rows:
                continue
            ncols = max(len(r) for r in rows)
            col_w = [avail_w / ncols] * ncols
            rl_rows: list[list[Any]] = []
            for r_idx, row_vals in enumerate(rows):
                st_cell = st_th if r_idx == 0 else st_td
                rl_rows.append(
                    [
                        Paragraph(
                            _md_inline_to_reportlab(row_vals[c_i] if c_i < len(row_vals) else ""),
                            st_cell,
                        )
                        for c_i in range(ncols)
                    ]
                )
            t = Table(rl_rows, colWidths=col_w, repeatRows=1)
            t_style = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
            for r_idx in range(2, len(rl_rows), 2):
                t_style.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#F8FAFC")))
            t.setStyle(TableStyle(t_style))
            story.append(t)
            story.append(Spacer(1, 8))
        else:
            story.append(Paragraph(_md_inline_to_reportlab(blk["text"]), st_body))

    def _draw_footer(canvas_obj: Any, doc_obj: Any) -> None:
        canvas_obj.saveState()
        canvas_obj.setFont("Helvetica", 8)
        canvas_obj.setFillColor(colors.HexColor("#64748B"))
        canvas_obj.drawString(0.75 * inch, 0.45 * inch, (title.strip() or "Document")[:70])
        canvas_obj.drawRightString(A4[0] - 0.75 * inch, 0.45 * inch, f"Page {doc_obj.page}")
        canvas_obj.restoreState()

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    raw_pdf = buf.getvalue()
    from pypdf import PdfReader

    page_count = len(PdfReader(io.BytesIO(raw_pdf)).pages)
    out_name = _ensure_ext(filename, "pdf", title)
    return ExportedDocument(
        filename=out_name,
        mime_type="application/pdf",
        file_format="pdf",
        content_bytes=raw_pdf,
        summary=f"PDF · {page_count} page{'s' if page_count != 1 else ''}",
        extracted_text=content[:12_000],
    )


# ---------------------------------------------------------------------------
# 5. Refined Markdown, CSV, JSON, and Plain Text Exporters
# ---------------------------------------------------------------------------


def export_markdown_md(title: str, content: str, *, filename: str = "") -> ExportedDocument:
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_title = title.strip() or "Document"
    md = (
        f"---\ntitle: {json.dumps(clean_title)}\nexported_at: {now_iso}\n---\n\n{content.strip()}\n"
    )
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
    sheets = extract_sheets_data(data_or_markdown, default_sheet=title)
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


def export_json_doc(title: str, content: str, *, filename: str = "") -> ExportedDocument:
    clean_title = title.strip() or "Document"
    sections = [{"heading": h, "content": b} for h, b in _parse_markdown_sections(content)]
    tables = [{"title": name, "rows": rows} for name, rows in extract_markdown_tables(content)]
    payload = {
        "title": clean_title,
        "exported_at": datetime.now(UTC).isoformat(),
        "sections": sections,
        "tables": tables,
        "markdown": content,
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


def export_plain_txt(title: str, content: str, *, filename: str = "") -> ExportedDocument:
    clean_title = title.strip() or "Document"
    lines: list[str] = [clean_title, "=" * min(len(clean_title), 60), ""]
    for blk in _parse_markdown_blocks(content):
        btype = blk["type"]
        if btype == "heading":
            txt = blk["text"].replace("**", "").replace("`", "")
            lines.extend(["", txt.upper() if blk["level"] == 1 else txt, "-" * min(len(txt), 40)])
        elif btype == "bullet":
            lines.append(f"  - {blk['text'].replace('**', '').replace('`', '')}")
        elif btype == "numbered":
            lines.append(f"  {blk['num']}. {blk['text'].replace('**', '').replace('`', '')}")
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
) -> ExportedDocument:
    """Dispatch refined export for any supported document format."""
    if fmt == "docx":
        return export_word_docx(title=title, content=content, filename=filename)
    if fmt == "xlsx":
        return export_excel_xlsx(
            filename=filename or _safe_stem(title),
            data_or_markdown=data_json or content,
            default_sheet=title[:31] or "Sheet1",
        )
    if fmt == "pptx":
        return export_pptx_deck(
            filename=filename or _safe_stem(title),
            title=title,
            slides_content=slides_content or content,
            theme=theme,
        )
    if fmt == "pdf":
        return export_pdf_doc(title=title, content=content, filename=filename)
    if fmt == "md":
        return export_markdown_md(title=title, content=content, filename=filename)
    if fmt == "csv":
        return export_csv_file(
            filename=filename or _safe_stem(title),
            data_or_markdown=data_json or content,
            title=title,
        )
    if fmt == "json":
        return export_json_doc(title=title, content=content, filename=filename)
    if fmt == "txt":
        return export_plain_txt(title=title, content=content, filename=filename)
    raise ValueError(f"Unsupported export format: {fmt}")
