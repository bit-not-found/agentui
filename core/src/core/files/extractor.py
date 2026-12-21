"""Refined per-format content extraction for uploaded documents, spreadsheets, decks, and images."""

from __future__ import annotations

import csv
import io
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_CODE_EXTS = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".html",
        ".css",
        ".scss",
        ".sql",
        ".sh",
        ".bash",
        ".zsh",
        ".rs",
        ".go",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".rb",
        ".php",
        ".toml",
        ".yaml",
        ".yml",
        ".xml",
        ".ini",
        ".env",
        ".dockerfile",
    }
)
_MAX_EXTRACTED_CHARS = 80_000


@dataclass(frozen=True)
class ExtractedFileContent:
    """Normalized text extraction + human-readable summary for an uploaded file."""

    file_format: str
    mime_type: str
    extracted_text: str
    summary: str
    is_image: bool = False


def detect_file_format(filename: str, mime_type: str | None = None) -> tuple[str, str]:
    """Return canonical `(file_format, mime_type)` for a filename & optional MIME."""
    ext = Path(filename).suffix.lower()
    guessed_mime, _ = mimetypes.guess_type(filename)
    mime = (mime_type or "").strip().lower()
    if not mime or mime == "application/octet-stream":
        mime = guessed_mime or "application/octet-stream"

    if ext == ".docx" or "wordprocessingml" in mime:
        return (
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    if ext == ".xlsx" or "spreadsheetml" in mime:
        return (
            "xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    if ext == ".pptx" or "presentationml" in mime:
        return (
            "pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
    if ext == ".pdf" or mime == "application/pdf":
        return "pdf", "application/pdf"
    if ext == ".csv" or mime == "text/csv":
        return "csv", "text/csv"
    if ext == ".tsv" or mime == "text/tab-separated-values":
        return "tsv", "text/tab-separated-values"
    if ext == ".json" or mime == "application/json":
        return "json", "application/json"
    if ext in (".md", ".markdown") or mime == "text/markdown":
        return "md", "text/markdown"
    if ext == ".txt" or mime == "text/plain":
        return "txt", "text/plain"
    if ext in _IMAGE_EXTS or mime.startswith("image/"):
        return "image", mime if mime.startswith("image/") else f"image/{ext.lstrip('.') or 'png'}"
    if ext in _CODE_EXTS:
        return "code", mime if mime.startswith("text/") else "text/plain"
    return "other", mime


def _escape_md_cell(val: object) -> str:
    return " ".join(str(val if val is not None else "").split()).replace("|", "\\|")[:180]


def _rows_to_markdown_table(rows: list[list[object]], *, max_rows: int = 80) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows[:max_rows])
    if width == 0:
        return ""
    header = [_escape_md_cell(rows[0][i] if i < len(rows[0]) else "") for i in range(width)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in rows[1:max_rows]:
        cells = [_escape_md_cell(r[i] if i < len(r) else "") for i in range(width)]
        lines.append("| " + " | ".join(cells) + " |")
    if len(rows) > max_rows:
        lines.append(f"\n_… {len(rows) - max_rows} additional row(s) truncated._")
    return "\n".join(lines)


def _docx_paragraph_to_markdown(p: object) -> str:
    """Convert a python-docx Paragraph into clean Markdown preserving inline bold/italic."""
    from docx.text.paragraph import Paragraph

    if not isinstance(p, Paragraph):
        return ""
    raw_txt = p.text.strip()
    if not raw_txt:
        return ""

    # Preserve inline bold/italic runs when present without producing noisy markers
    parts: list[str] = []
    for run in p.runs:
        rt = run.text
        if not rt:
            continue
        stripped = rt.strip()
        if not stripped:
            parts.append(rt)
            continue
        lead = rt[: len(rt) - len(rt.lstrip())]
        trail = rt[len(rt.rstrip()) :]
        if run.bold and run.italic:
            parts.append(f"{lead}***{stripped}***{trail}")
        elif run.bold:
            parts.append(f"{lead}**{stripped}**{trail}")
        elif run.italic:
            parts.append(f"{lead}*{stripped}*{trail}")
        else:
            parts.append(rt)
    inline_txt = "".join(parts).strip() or raw_txt

    style_name = (p.style.name if p.style else "").lower()
    p_pr = p._p.pPr
    has_num_pr = (
        p_pr is not None
        and p_pr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}numPr")
        is not None
    )

    if style_name.startswith("heading 1") or style_name == "title":
        return f"# {raw_txt}"
    if style_name.startswith("heading 2") or style_name == "subtitle":
        return f"## {raw_txt}"
    if style_name.startswith("heading 3"):
        return f"### {raw_txt}"
    if style_name.startswith("heading 4"):
        return f"#### {raw_txt}"
    if "quote" in style_name:
        return f"> {inline_txt}"
    if has_num_pr or "list" in style_name or "bullet" in style_name:
        return f"- {inline_txt}"
    return inline_txt


def _extract_docx(raw: bytes) -> tuple[str, str]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(raw))
    blocks: list[str] = []
    para_count = 0
    table_count = 0

    # Walk body children in true document order (preserving interleaved paragraphs & tables)
    body = doc.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            md_line = _docx_paragraph_to_markdown(para)
            if md_line:
                para_count += 1
                blocks.append(md_line)
        elif tag == "tbl":
            tbl = Table(child, doc)
            table_count += 1
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md_tbl = _rows_to_markdown_table(rows, max_rows=60)
            if md_tbl:
                blocks.append(md_tbl)

    # Fallback: capture any text inside drawing/textbox XML if body paragraphs were empty
    if not blocks:
        tx_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
        loose = [el.text.strip() for el in body.iter(tx_ns) if el.text and el.text.strip()]
        if loose:
            blocks.append(" ".join(loose))
            para_count = 1

    # Join consecutive bullet lines with single newline; other blocks with blank line
    out_lines: list[str] = []
    for blk in blocks:
        if out_lines and blk.startswith("- ") and out_lines[-1].startswith("- "):
            out_lines.append(blk)
        elif out_lines:
            out_lines.append("")
            out_lines.append(blk)
        else:
            out_lines.append(blk)

    text = "\n".join(out_lines)[:_MAX_EXTRACTED_CHARS]
    summary = f"{para_count} paragraphs" + (
        f" · {table_count} table{'s' if table_count != 1 else ''}" if table_count else ""
    )
    return text, summary


def _extract_xlsx(raw: bytes) -> tuple[str, str]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(raw), data_only=True, read_only=True)
    sections: list[str] = []
    total_rows = 0
    sheet_names = wb.sheetnames
    try:
        for name in sheet_names[:12]:
            ws = wb[name]
            rows: list[list[object]] = []
            for row in ws.iter_rows(values_only=True):
                if any(cell is not None and str(cell).strip() != "" for cell in row):
                    rows.append(list(row))
                if len(rows) >= 120:
                    break
            total_rows += len(rows)
            if rows:
                md_tbl = _rows_to_markdown_table(rows, max_rows=60)
                sections.append(f"## Sheet: {name} ({len(rows)} rows)\n\n{md_tbl}")
            else:
                sections.append(f"## Sheet: {name} (empty)")
    finally:
        wb.close()

    text = "\n\n".join(sections)[:_MAX_EXTRACTED_CHARS]
    n_sheets = len(sheet_names)
    summary = f"{n_sheets} sheet{'s' if n_sheets != 1 else ''} · {total_rows} rows"
    return text, summary


def _extract_pptx(raw: bytes) -> tuple[str, str]:
    from pptx import Presentation

    prs = Presentation(io.BytesIO(raw))
    slides_md: list[str] = []
    for idx, slide in enumerate(prs.slides, 1):
        title_txt = ""
        if slide.shapes.title and slide.shapes.title.text:
            title_txt = slide.shapes.title.text.strip()
        lines: list[str] = [f"## Slide {idx}" + (f": {title_txt}" if title_txt else "")]
        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    t = p.text.strip()
                    if t:
                        lines.append(f"- {t}")
            if shape.has_table:
                rows = [[c.text.strip() for c in r.cells] for r in shape.table.rows]
                md_tbl = _rows_to_markdown_table(rows, max_rows=30)
                if md_tbl:
                    lines.append("\n" + md_tbl)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                lines.append(f"\n> Speaker notes: {notes[:500]}")
        slides_md.append("\n".join(lines))

    n_slides = len(prs.slides)
    text = "\n\n".join(slides_md)[:_MAX_EXTRACTED_CHARS]
    summary = f"{n_slides} slide{'s' if n_slides != 1 else ''}"
    return text, summary


def _extract_pdf(raw: bytes) -> tuple[str, str]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    pages_out: list[str] = []
    total_pages = len(reader.pages)
    for idx, page in enumerate(reader.pages[:80], 1):
        ptxt = (page.extract_text() or "").strip()
        if ptxt:
            pages_out.append(f"### Page {idx}\n{ptxt}")
    text = "\n\n".join(pages_out)[:_MAX_EXTRACTED_CHARS]
    if not text:
        text = "(No selectable text extracted — PDF may contain scanned images.)"
    summary = f"{total_pages} page{'s' if total_pages != 1 else ''}"
    return text, summary


def _extract_csv_tsv(raw: bytes, *, delimiter: str) -> tuple[str, str]:
    decoded = raw.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(decoded), delimiter=delimiter)
    rows: list[list[object]] = []
    for row in reader:
        if any(cell.strip() for cell in row):
            rows.append(list(row))
        if len(rows) >= 150:
            break
    cols = max((len(r) for r in rows), default=0)
    md_tbl = _rows_to_markdown_table(rows, max_rows=70)
    summary = f"{len(rows)} rows · {cols} cols"
    return md_tbl[:_MAX_EXTRACTED_CHARS], summary


def _extract_image(raw: bytes, filename: str) -> tuple[str, str]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            fmt = img.format or Path(filename).suffix.lstrip(".").upper() or "IMAGE"
            summary = f"{fmt} · {w}×{h}"
            return f"Image file `{filename}` ({fmt}, {w}×{h}, mode {img.mode}).", summary
    except Exception:
        return f"Image file `{filename}` ({len(raw)} bytes).", "image"


def extract_uploaded_file(
    *, filename: str, raw: bytes, mime_type: str | None = None
) -> ExtractedFileContent:
    """Extract clean, structured text & summary for any supported uploaded file."""
    file_format, resolved_mime = detect_file_format(filename, mime_type)
    try:
        if file_format == "docx":
            txt, summary = _extract_docx(raw)
        elif file_format == "xlsx":
            txt, summary = _extract_xlsx(raw)
        elif file_format == "pptx":
            txt, summary = _extract_pptx(raw)
        elif file_format == "pdf":
            txt, summary = _extract_pdf(raw)
        elif file_format in ("csv", "tsv"):
            txt, summary = _extract_csv_tsv(raw, delimiter="\t" if file_format == "tsv" else ",")
        elif file_format == "image":
            txt, summary = _extract_image(raw, filename)
            return ExtractedFileContent(
                file_format="image",
                mime_type=resolved_mime,
                extracted_text=txt,
                summary=summary,
                is_image=True,
            )
        elif file_format == "json":
            decoded = raw.decode("utf-8-sig", errors="replace")
            try:
                parsed = json.loads(decoded)
                pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
                kind_lbl = (
                    f"{len(parsed)} items"
                    if isinstance(parsed, list)
                    else (f"{len(parsed)} keys" if isinstance(parsed, dict) else "JSON")
                )
                txt, summary = pretty[:_MAX_EXTRACTED_CHARS], f"JSON · {kind_lbl}"
            except json.JSONDecodeError:
                lines = decoded.splitlines()
                txt, summary = decoded[:_MAX_EXTRACTED_CHARS], f"{len(lines)} lines"
        else:
            decoded = raw.decode("utf-8-sig", errors="replace")
            lines = decoded.splitlines()
            txt = decoded[:_MAX_EXTRACTED_CHARS]
            summary = f"{len(lines)} line{'s' if len(lines) != 1 else ''}"
    except Exception as exc:
        txt = f"(Could not parse {filename} as {file_format}: {exc})"
        summary = f"{file_format.upper()} (raw)"

    return ExtractedFileContent(
        file_format=file_format,
        mime_type=resolved_mime,
        extracted_text=txt,
        summary=summary,
        is_image=False,
    )
