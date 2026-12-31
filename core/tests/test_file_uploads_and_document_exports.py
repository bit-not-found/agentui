"""Tests for File Uploads, Extraction, Refined Multi-Format Document Exports, and Chat."""

from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from openpyxl import load_workbook
from PIL import Image
from pptx import Presentation
from pypdf import PdfReader

from core.config import Settings
from core.files.exporter import (
    export_document_by_format,
    extract_sheets_data,
    find_table_data,
    parse_slides_from_text,
)
from core.llm.ollama import OllamaClient
from core.main import create_app


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for ch in self._chunks:
            yield (json.dumps(ch) + "\n").encode("utf-8")


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").strip())
        if ev_name and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_autofix_table_and_slide_parsers_and_all_eight_refined_exporters() -> None:
    """Verify recursive JSON auto-fixer, slide parser, and all 8 refined document formats."""
    # 1) Recursive JSON auto-fix (nested sheets, list of objects, Markdown pipe tables)
    nested = {
        "sheets": [
            {
                "name": "Revenue",
                "data": [
                    ["Quarter", "Revenue", "Growth", "Total"],
                    ["Q1", "$120,000", "12.5%", "=B2"],
                    ["Q2", "$150,000", "25.0%", "=SUM(B2:B3)"],
                ],
            },
            {
                "name": "Team",
                "rows": [
                    {"Name": "Alice", "Role": "Lead"},
                    {"Name": "Bob", "Role": "Engineer"},
                ],
            },
        ]
    }
    assert find_table_data(nested)[0] == ["Quarter", "Revenue", "Growth", "Total"]
    sheets = extract_sheets_data(json.dumps(nested))
    assert [name for name, _ in sheets] == ["Revenue", "Team"]
    assert sheets[1][1][0] == ["Name", "Role"]

    # Markdown table fallback
    md_doc = (
        "# Quarterly Review\n\n"
        "Summary with **bold** and `inline_code`.\n\n"
        "## Highlights\n"
        "- Launched **Local Agent Core** file uploads\n"
        "- Added refined multi-format exports\n\n"
        "## Metrics\n"
        "| Metric | Value | Change |\n"
        "| --- | --- | --- |\n"
        "| Latency | 120ms | -40% |\n"
        "| Users | 1500 | +22% |\n\n"
        "```python\nprint('hello')\n```\n"
    )
    md_sheets = extract_sheets_data(md_doc)
    assert md_sheets[0][0] == "Metrics"
    assert md_sheets[0][1][1] == ["Latency", "120ms", "-40%"]

    # Slide parser handles plain text & JSON
    slides_txt = parse_slides_from_text(
        "Slide 1: Architecture\n- Local SQLite storage\n- Fast CPU loop\n\n"
        "Slide 2: Roadmap\n- Plugin SDK\n- Offline Sync"
    )
    assert len(slides_txt) == 2
    assert slides_txt[0]["title"] == "Architecture"

    # 2) Round-trip verify ALL 8 exporters!
    # Word (.docx)
    docx_out = export_document_by_format(fmt="docx", title="Quarterly Review", content=md_doc)
    assert docx_out.filename.endswith(".docx")
    from docx import Document

    parsed_doc = Document(io.BytesIO(docx_out.content_bytes))
    full_docx_txt = "\n".join(p.text for p in parsed_doc.paragraphs)
    assert "Quarterly Review" in full_docx_txt
    assert len(parsed_doc.tables) >= 2  # code block table + Markdown data table

    # Excel (.xlsx) — multi-sheet, formulas, numeric coercion, AutoFilter, frozen header!
    xlsx_out = export_document_by_format(
        fmt="xlsx", title="Financials", content="", data_json=json.dumps(nested)
    )
    wb = load_workbook(io.BytesIO(xlsx_out.content_bytes), data_only=False)
    assert wb.sheetnames == ["Revenue", "Team"]
    ws_rev = wb["Revenue"]
    assert ws_rev.freeze_panes == "A2"
    assert ws_rev.auto_filter.ref is not None
    assert ws_rev["B2"].value == 120000.0
    assert ws_rev["C2"].value == pytest.approx(0.125)
    assert ws_rev["D3"].value == "=SUM(B2:B3)"
    wb.close()

    # PowerPoint (.pptx) — 16:9 cover + content slides + speaker notes!
    slides_json = json.dumps(
        [
            {
                "title": "Executive Overview",
                "bullets": ["Fast local AI", "Zero cloud lock-in"],
                "notes": "Speak slowly",
            },
            {"title": "Key Numbers", "content": "| KPI | Score |\n|---|---|\n| Speed | 98 |"},
        ]
    )
    pptx_out = export_document_by_format(
        fmt="pptx", title="Product Deck", content="", slides_content=slides_json
    )
    prs = Presentation(io.BytesIO(pptx_out.content_bytes))
    assert len(prs.slides) == 3  # 1 cover + 2 content slides
    assert prs.slides[1].notes_slide.notes_text_frame.text == "Speak slowly"

    # PDF (.pdf)
    pdf_out = export_document_by_format(fmt="pdf", title="Quarterly Review", content=md_doc)
    reader = PdfReader(io.BytesIO(pdf_out.content_bytes))
    assert len(reader.pages) >= 1
    pdf_txt = "\n".join(p.extract_text() or "" for p in reader.pages)
    assert "Quarterly Review" in pdf_txt and "Latency" in pdf_txt

    # MD, CSV, JSON, TXT
    md_out = export_document_by_format(fmt="md", title="Quarterly Review", content=md_doc)
    assert md_out.content_bytes.startswith(b"---\ntitle:")

    csv_out = export_document_by_format(fmt="csv", title="Metrics", content=md_doc)
    assert csv_out.content_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
    assert b"Latency,120ms,-40%" in csv_out.content_bytes

    json_out = export_document_by_format(fmt="json", title="Quarterly Review", content=md_doc)
    jdata = json.loads(json_out.content_bytes.decode("utf-8"))
    assert jdata["title"] == "Quarterly Review"
    assert len(jdata["tables"]) == 1

    txt_out = export_document_by_format(fmt="txt", title="Quarterly Review", content=md_doc)
    assert "QUARTERLY REVIEW" in txt_out.content_bytes.decode("utf-8").upper()


@pytest.mark.asyncio
async def test_files_upload_extraction_export_and_conversation_export_api(tmp_path: Path) -> None:
    """Verify upload extraction (DOCX/XLSX/PPTX/PDF/PNG), download, export & UI hooks."""
    cfg = Settings(db_path=tmp_path / "files_api.db", files_dir=tmp_path / "files")
    app = create_app(settings=cfg)

    # Create sample binaries using our own exporters + Pillow
    sample_docx = export_document_by_format(
        fmt="docx", title="Design Spec", content="# Scope\nBuild local uploads cleanly."
    )
    sample_xlsx = export_document_by_format(
        fmt="xlsx",
        title="Budget",
        content="",
        data_json=json.dumps([["Item", "Cost"], ["Laptop", "$1500"]]),
    )
    sample_pdf = export_document_by_format(
        fmt="pdf", title="Audit Memo", content="Security audit passed with zero critical findings."
    )
    img_buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(30, 64, 175)).save(img_buf, format="PNG")
    sample_png = img_buf.getvalue()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1) UI serves upload controls, Files modal, and Export menu wiring
        home = await client.get("/")
        assert home.status_code == 200
        assert 'id="attachFileBtn"' in home.text
        assert 'id="fileUploadInput"' in home.text
        assert 'id="openFilesBtn"' in home.text
        assert 'id="filesDialog"' in home.text
        assert "Export ▾" in home.text

        # 2) Upload DOCX, XLSX, PDF, and PNG
        r_docx = await client.post(
            "/api/files/upload",
            files={"file": ("spec.docx", sample_docx.content_bytes, sample_docx.mime_type)},
        )
        assert r_docx.status_code == 201
        d_docx = r_docx.json()
        assert d_docx["file_format"] == "docx"
        assert "Build local uploads cleanly" in d_docx["preview_text"]

        r_xlsx = await client.post(
            "/api/files/upload",
            files={"file": ("budget.xlsx", sample_xlsx.content_bytes, sample_xlsx.mime_type)},
        )
        assert r_xlsx.status_code == 201
        assert "Laptop" in r_xlsx.json()["preview_text"]

        r_pdf = await client.post(
            "/api/files/upload",
            files={"file": ("audit.pdf", sample_pdf.content_bytes, "application/pdf")},
        )
        assert r_pdf.status_code == 201
        assert "zero critical findings" in r_pdf.json()["preview_text"]

        r_png = await client.post(
            "/api/files/upload",
            files={"file": ("diagram.png", sample_png, "image/png")},
        )
        assert r_png.status_code == 201
        assert "64×48" in r_png.json()["summary"]

        # Incognito upload is hidden from normal /api/files listing
        r_inc = await client.post(
            "/api/files/upload",
            files={"file": ("secret.txt", b"private note", "text/plain")},
            data={"incognito": "true"},
        )
        assert r_inc.status_code == 201
        listed = (await client.get("/api/files")).json()
        listed_ids = {f["id"] for f in listed}
        assert d_docx["id"] in listed_ids
        assert r_inc.json()["id"] not in listed_ids

        # Upload with a stale/nonexistent conversation_id must succeed safely (no FK 500!)
        r_stale = await client.post(
            "/api/files/upload",
            files={"file": ("notes.txt", b"hello\x0cworld", "text/plain")},
            data={"conversation_id": "conv_nonexistent_123"},
        )
        assert r_stale.status_code == 201
        assert r_stale.json()["conversation_id"] is None

        # 3) On-demand POST /api/files/export (including control chars) & download content
        exp = await client.post(
            "/api/files/export",
            json={
                "title": "Executive Brief",
                "content": "## Summary\n- Revenue grew **22%** in Q4.\x0c\x00",
                "format": "pptx",
                "conversation_id": "conv_nonexistent_123",
            },
        )
        assert exp.status_code == 201
        exp_data = exp.json()
        assert exp_data["file_format"] == "pptx"
        dl = await client.get(exp_data["download_url"])
        assert dl.status_code == 200
        assert len(Presentation(io.BytesIO(dl.content)).slides) == 2

        # Export with control chars to DOCX & PDF succeeds cleanly
        for fmt in ("docx", "pdf", "xlsx"):
            r_fmt = await client.post(
                "/api/files/export",
                json={
                    "title": "Clean Export",
                    "content": (
                        "# Title\n\nText\x0c\x00 with **bold**.\n\n| A | B |\n|---|---|\n| 1 | 2 |"
                    ),
                    "format": fmt,
                },
            )
            assert r_fmt.status_code == 201, r_fmt.text

        # 4) Delete file cleans up disk + DB
        del_r = await client.delete(f"/api/files/{d_docx['id']}")
        assert del_r.status_code == 200
        assert (await client.get(f"/api/files/{d_docx['id']}")).status_code == 404


@pytest.mark.asyncio
async def test_chat_with_uploaded_attachment_and_document_generator_tool_e2e(
    tmp_path: Path,
) -> None:
    """E2E: CSV upload -> model reads extracted content -> generate_excel_file -> persisted!"""

    class _DocAgentOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.seen_sys_prompts: list[str] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "suns3t:latest"}]})
            if path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "2B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                sys_text = body["messages"][0]["content"]
                self.seen_sys_prompts.append(sys_text)
                tool_names = [t["function"]["name"] for t in (body.get("tools") or [])]

                if body.get("tools") and "generate_excel_file" in tool_names:
                    assert "Attached File: sales.csv" in sys_text
                    assert "Widget Pro" in sys_text
                    chunks = [
                        {
                            "model": "suns3t:latest",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_xlsx_1",
                                        "function": {
                                            "name": "generate_excel_file",
                                            "arguments": {
                                                "filename": "sales_summary.xlsx",
                                                "data_json": json.dumps(
                                                    {
                                                        "sheets": [
                                                            {
                                                                "name": "Summary",
                                                                "data": [
                                                                    ["Product", "Units", "Revenue"],
                                                                    ["Widget Pro", 50, "$5,000"],
                                                                    [
                                                                        "Total",
                                                                        "=SUM(B2:B2)",
                                                                        "=SUM(C2:C2)",
                                                                    ],
                                                                ],
                                                            }
                                                        ]
                                                    }
                                                ),
                                            },
                                        },
                                    }
                                ],
                            },
                            "done": False,
                        },
                        {
                            "model": "suns3t:latest",
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                chunks = [
                    {
                        "model": "suns3t:latest",
                        "message": {
                            "role": "assistant",
                            "content": "I analyzed `sales.csv` and generated `sales_summary.xlsx`.",
                        },
                        "done": False,
                    },
                    {
                        "model": "suns3t:latest",
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))
            return httpx.Response(404)

    fake_ollama = _DocAgentOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    cfg = Settings(
        db_path=tmp_path / "doc_e2e.db",
        files_dir=tmp_path / "files",
        enable_fast_orchestrator=False,
    )
    app = create_app(settings=cfg, ollama_client=ollama)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]

        # 1) Upload CSV first
        csv_bytes = b"Product,Units,Revenue\nWidget Pro,50,$5000\n"
        up = await client.post(
            "/api/files/upload",
            files={"file": ("sales.csv", csv_bytes, "text/csv")},
            data={"conversation_id": cid},
        )
        assert up.status_code == 201
        up_info = up.json()

        # 2) Send chat message attaching the uploaded CSV + asking for an Excel workbook (.xlsx)
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={
                "model": "suns3t:latest",
                "parts": [
                    {
                        "type": "text",
                        "text": "Create an Excel spreadsheet (.xlsx) summarizing this sales.csv",
                    },
                    {
                        "type": "file",
                        "name": up_info["filename"],
                        "mime": up_info["mime_type"],
                        "ref": up_info["download_url"],
                        "file_id": up_info["id"],
                        "size_bytes": up_info["size_bytes"],
                        "file_format": up_info["file_format"],
                        "download_url": up_info["download_url"],
                        "kind": "upload",
                    },
                ],
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # Attached file loaded & Excel file event emitted!
        file_events = [d for n, d in events if n == "file"]
        assert len(file_events) == 1
        assert file_events[0]["name"] == "sales_summary.xlsx"
        assert file_events[0]["file_format"] == "xlsx"

        # Download the generated workbook and verify formula!
        dl = await client.get(file_events[0]["download_url"])
        assert dl.status_code == 200
        wb = load_workbook(io.BytesIO(dl.content), data_only=False)
        assert wb["Summary"]["C3"].value == "=SUM(C2:C2)"
        wb.close()

        # Persisted on assistant message in conversation history!
        detail = (await client.get(f"/api/conversations/{cid}")).json()
        asst_file_parts = [
            p
            for m in detail["messages"]
            if m["role"] == "assistant"
            for p in m["parts"]
            if p["type"] == "file"
        ]
        assert len(asst_file_parts) == 1
        assert asst_file_parts[0]["name"] == "sales_summary.xlsx"

        # Export entire conversation cleanly to DOCX!
        conv_exp = await client.post(
            f"/api/conversations/{cid}/export",
            json={"format": "docx"},
        )
        assert conv_exp.status_code == 201
        assert conv_exp.json()["file_format"] == "docx"

    await ollama.aclose()


@pytest.mark.asyncio
async def test_template_styled_exports_and_future_custom_templates(tmp_path: Path) -> None:
    """Verify every built-in and future custom template styles PDF/DOCX/MD without YAML leakage."""
    from docx import Document

    templates_dir = tmp_path / "templates" / "markdown"
    templates_dir.mkdir(parents=True, exist_ok=True)
    # Drop a brand-new future custom JSON template on disk to verify zero-hardcoding support
    (templates_dir / "nordic-future.json").write_text(
        json.dumps(
            {
                "id": "nordic-future",
                "name": "Nordic Future",
                "tagline": "Custom 2-column monograph",
                "accent": "#0d9488",
                "paper_default": "sepia",
                "layout": {
                    "header_style": "magazine_hero",
                    "columns": 2,
                    "drop_cap": True,
                    "section_counters": True,
                    "ornamental_hr": "· · ·",
                    "pull_quotes": True,
                    "running_header": True,
                    "indent_paragraphs": True,
                },
                "typography": {
                    "font_family": '"Georgia", serif',
                    "heading_font": '"Inter", sans-serif',
                    "base_size_px": 16.5,
                    "line_height": 1.8,
                    "max_width_px": 720,
                },
                "custom_css": (
                    '.reader-article-shell[data-template="nordic-future"] h2 '
                    "{ text-transform: uppercase; border-bottom: 1px solid #ccc; }"
                ),
            }
        ),
        encoding="utf-8",
    )

    cfg = Settings(
        db_path=tmp_path / "tpl_exports.db",
        files_dir=tmp_path / "files",
        templates_dir=templates_dir,
    )
    app = create_app(settings=cfg)

    sample_md = (
        "---\n"
        'title: "Arcade Token Build Plan"\n'
        'subtitle: "QR Token System Plan"\n'
        'author: "Panashe"\n'
        'date: "2026-12-27"\n'
        'category: "Business"\n'
        "tags: [markdown, arcade]\n"
        "---\n\n"
        "# Arcade Token Build Plan\n\n"
        "Print out token cards that users redeem by scanning. The tokens are QR codes "
        "acting as promotional business cards.\n\n"
        "---\n\n"
        "## Ownership\n\n"
        "Users connect to the local arcade kiosk and claim their account via QR.\n\n"
        "> [!NOTE] Hardware Idea\n"
        "> Use a local camera module as an instant QR scanner.\n\n"
        "> Good design makes local software feel like a printed book.\n\n"
        "- [x] Design card layout\n"
        "- [ ] Wire local token scanner\n\n"
        "## Auth\n\n"
        "Local auth gates web games hosted directly on the machine.\n"
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1) Penguin Classic PDF: clean frontmatter, drop cap, 0.1 counters, sepia colophon
        r_pdf = await client.post(
            "/api/files/export",
            json={
                "title": "Arcade Plan",
                "content": sample_md,
                "format": "pdf",
                "template_id": "penguin-classic",
                "paper_tone": "sepia",
                "font_size_px": 17,
                "line_height": 1.82,
            },
        )
        assert r_pdf.status_code == 201, r_pdf.text
        pdf_meta = r_pdf.json()
        assert "The Penguin Classic" in pdf_meta["summary"]
        pdf_bytes = (await client.get(pdf_meta["download_url"])).content
        pdf_reader = PdfReader(io.BytesIO(pdf_bytes))
        pdf_text = "\n".join(p.extract_text() or "" for p in pdf_reader.pages)
        assert "Arcade Token Build Plan" in pdf_text
        assert "Panashe" in pdf_text
        assert "0.1" in pdf_text and "Ownership" in pdf_text
        assert "Typeset in The Penguin Classic" in pdf_text
        assert 'subtitle: "QR Token System Plan"' not in pdf_text
        assert "tags: [markdown" not in pdf_text

        # 2) Multi-column & indie templates (Broadsheet, Academic, Zine, custom Nordic Future)
        for tpl_id in ("broadsheet", "academic-paper", "brutalist-zine", "nordic-future"):
            r_tpl = await client.post(
                "/api/files/export",
                json={
                    "title": "Arcade Plan",
                    "content": sample_md,
                    "format": "pdf",
                    "template_id": tpl_id,
                },
            )
            assert r_tpl.status_code == 201, f"{tpl_id} failed: {r_tpl.text}"
            dl = (await client.get(r_tpl.json()["download_url"])).content
            txt = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(dl)).pages)
            assert "Arcade Token Build Plan" in txt.title() or "ARCADE TOKEN BUILD PLAN" in txt
            assert "tags: [markdown" not in txt

        # 3) Word DOCX with custom 2-column sepia template: background, columns, counters
        r_docx = await client.post(
            "/api/files/export",
            json={
                "title": "Arcade Plan",
                "content": sample_md,
                "format": "docx",
                "template_id": "nordic-future",
                "paper_tone": "sepia",
            },
        )
        assert r_docx.status_code == 201, r_docx.text
        docx_bytes = (await client.get(r_docx.json()["download_url"])).content
        parsed_docx = Document(io.BytesIO(docx_bytes))
        docx_txt = "\n".join(p.text for p in parsed_docx.paragraphs)
        assert "Arcade Token Build Plan" in docx_txt
        assert "0.1" in docx_txt and "OWNERSHIP" in docx_txt
        assert 'subtitle: "QR Token System Plan"' not in docx_txt
        assert "w:background" in parsed_docx.element.xml
        assert 'w:num="2"' in parsed_docx.element.xml

        # 4) Markdown export merges existing YAML frontmatter cleanly (no duplicate --- headers)
        r_md = await client.post(
            "/api/files/export",
            json={
                "title": "Arcade Plan",
                "content": sample_md,
                "format": "md",
                "template_id": "penguin-classic",
                "paper_tone": "sepia",
            },
        )
        assert r_md.status_code == 201, r_md.text
        md_out = (await client.get(r_md.json()["download_url"])).content.decode("utf-8")
        assert md_out.startswith('---\ntitle: "Arcade Token Build Plan"\n')
        assert 'template: "penguin-classic"' in md_out
        assert 'author: "Panashe"' in md_out
        assert md_out.count("\n---\n") == 2  # 1 frontmatter close + 1 body horizontal rule
