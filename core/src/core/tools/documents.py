"""Native local Document Generator & Multi-Format Export Tools.

Generates styled Word (.docx), multi-sheet Excel (.xlsx with recursive JSON auto-fix & formulas),
16:9 PowerPoint (.pptx from JSON or plain text/Markdown), PDF (.pdf), Markdown, CSV, JSON, and
plain text files stored natively in Local Agent Core's FileStore with zero external API keys.
"""

from __future__ import annotations

from typing import Literal

import anyio

from core.agent.events import RunEvent
from core.files.exporter import (
    ExportedDocument,
    ExportFormat,
    export_document_by_format,
    export_excel_xlsx,
    export_pdf_doc,
    export_pptx_deck,
    export_word_docx,
)
from core.files.storage import FileStore, format_size_bytes
from core.tools.base import ToolContext, ToolResult, ToolSource
from core.tools.native import build_tool_from_callable
from core.tools.registry import ToolRegistry


def register_document_tools(registry: ToolRegistry, *, file_store: FileStore) -> None:
    """Register native document generation & multi-format export tools."""

    async def _persist_and_emit(exported: ExportedDocument, ctx: ToolContext | None) -> ToolResult:
        conv_id = ctx.conversation_id if ctx else None
        incognito = bool(ctx.valves.get("_incognito")) if ctx else False
        rec = await file_store.save_export(
            filename=exported.filename,
            raw=exported.content_bytes,
            mime_type=exported.mime_type,
            file_format=exported.file_format,
            summary=exported.summary,
            extracted_text=exported.extracted_text,
            conversation_id=None if incognito else conv_id,
            incognito=incognito,
        )
        if ctx is not None:
            await ctx.emit(
                RunEvent.file(
                    file_id=rec.id,
                    name=rec.filename,
                    mime=rec.mime_type,
                    ref=rec.download_url,
                    download_url=rec.download_url,
                    size_bytes=rec.size_bytes,
                    file_format=rec.file_format,
                    summary=rec.summary,
                    kind="export",
                )
            )
        return ToolResult(
            ok=True,
            content=(
                f"Document generated successfully!\n"
                f"- **File:** `{rec.filename}` ({format_size_bytes(rec.size_bytes)})\n"
                f"- **Details:** {rec.summary}\n"
                f"- **Download:** [{rec.filename}]({rec.download_url})"
            ),
        )

    async def generate_word_doc(
        title: str,
        content: str,
        filename: str = "",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Generate a publication-styled Word document (.docx) from Markdown content
        (supports headings, bold, italic, inline code, bullet/numbered lists, tables, code blocks).
        :param title: Document title shown in header & footer
        :param content: Full Markdown document body
        :param filename: Optional output filename (defaults to sanitized title.docx)
        """
        try:
            exported = await anyio.to_thread.run_sync(
                lambda: export_word_docx(title=title, content=content, filename=filename)
            )
            return await _persist_and_emit(exported, ctx)
        except Exception as exc:
            return ToolResult(ok=False, content=f"Word export error: {exc}", error="docx_error")

    async def generate_excel_file(
        filename: str,
        data_json: str,
        sheet_name: str = "Sheet1",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Generate a styled Excel workbook (.xlsx) with frozen headers, AutoFilter, formulas,
        currency/percent formatting, and automatic JSON/multi-sheet/Markdown-table auto-fix.
        :param filename: Output workbook filename (e.g. budget_2026.xlsx)
        :param data_json: JSON (2D list, list of objects, {"sheets": [...]}, or Markdown table)
        :param sheet_name: Default worksheet name when input has a single table
        """
        try:
            exported = await anyio.to_thread.run_sync(
                lambda: export_excel_xlsx(
                    filename=filename,
                    data_or_markdown=data_json,
                    default_sheet=sheet_name or "Sheet1",
                )
            )
            return await _persist_and_emit(exported, ctx)
        except Exception as exc:
            return ToolResult(ok=False, content=f"Excel export error: {exc}", error="xlsx_error")

    async def generate_pptx_file(
        filename: str,
        title: str,
        slides_content: str,
        theme: Literal["dark", "light"] = "dark",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Generate a modern widescreen 16:9 PowerPoint presentation (.pptx) with cover slide,
        styled bullet hierarchy, optional tables, slide numbers, and speaker notes.
        :param filename: Output deck filename (e.g. q4_review.pptx)
        :param title: Main presentation title for the cover slide
        :param slides_content: JSON slide list or plain text/Markdown ("Slide 1: Title\n- bullet")
        :param theme: Visual theme ('dark' or 'light')
        """
        try:
            exported = await anyio.to_thread.run_sync(
                lambda: export_pptx_deck(
                    filename=filename,
                    title=title,
                    slides_content=slides_content,
                    theme=theme,
                )
            )
            return await _persist_and_emit(exported, ctx)
        except Exception as exc:
            return ToolResult(ok=False, content=f"PPTX export error: {exc}", error="pptx_error")

    async def generate_pdf_doc(
        title: str,
        content: str,
        filename: str = "",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Generate a clean, print-ready PDF (.pdf) report from Markdown (headings, tables, lists,
        code blocks, quotes, and running page numbers).
        :param title: Report title
        :param content: Full Markdown content
        :param filename: Optional output filename
        """
        try:
            exported = await anyio.to_thread.run_sync(
                lambda: export_pdf_doc(title=title, content=content, filename=filename)
            )
            return await _persist_and_emit(exported, ctx)
        except Exception as exc:
            return ToolResult(ok=False, content=f"PDF export error: {exc}", error="pdf_error")

    async def export_document(
        title: str,
        content: str,
        format: ExportFormat = "docx",
        filename: str = "",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """
        Export content cleanly to any supported format (docx, xlsx, pptx, pdf, md, csv, json, txt).
        :param title: Document title
        :param content: Markdown, JSON table data, or slide outline to export
        :param format: Target format: docx, xlsx, pptx, pdf, md, csv, json, or txt
        :param filename: Optional output filename
        """
        try:
            exported = await anyio.to_thread.run_sync(
                lambda: export_document_by_format(
                    fmt=format,
                    title=title,
                    content=content,
                    filename=filename,
                )
            )
            return await _persist_and_emit(exported, ctx)
        except Exception as exc:
            return ToolResult(ok=False, content=f"Export error: {exc}", error="export_error")

    registry.register(
        build_tool_from_callable(
            generate_word_doc,
            tool_id="native:generate_word_doc",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
        )
    )
    registry.register(
        build_tool_from_callable(
            generate_excel_file,
            tool_id="native:generate_excel_file",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
        )
    )
    registry.register(
        build_tool_from_callable(
            generate_pptx_file,
            tool_id="native:generate_pptx_file",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
        )
    )
    registry.register(
        build_tool_from_callable(
            generate_pdf_doc,
            tool_id="native:generate_pdf_doc",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
        )
    )
    registry.register(
        build_tool_from_callable(
            export_document,
            tool_id="native:export_document",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
        )
    )
