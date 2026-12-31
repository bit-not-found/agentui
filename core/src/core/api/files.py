"""File Uploads and Refined Multi-Format Document Export REST API."""

from __future__ import annotations

import logging
from typing import Literal

import anyio
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from core.files.exporter import ExportFormat, export_document_by_format
from core.files.extractor import extract_uploaded_file
from core.files.pdf_studio import (
    PdfAccentColor,
    PdfBookmark,
    PdfLayoutTheme,
    PdfNote,
    PdfNotebookPaper,
    PdfNoteKind,
    PdfPaperTone,
    PdfReadingState,
    PdfStudyStore,
    export_study_markdown,
    extract_pdf_page_text,
    extract_pdf_pages_markdown,
    inspect_pdf,
    render_pdf_page,
    search_pdf_pages,
)
from core.files.storage import FileKind, FileStore, StoredFileRecord, format_size_bytes
from core.schemas import TextPart
from core.store.repo import Repository

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["files"])


class FileInfoResponse(BaseModel):
    id: str
    filename: str
    mime_type: str
    size_bytes: int
    size_label: str
    kind: FileKind
    file_format: str
    summary: str = ""
    preview_text: str = ""
    download_url: str
    conversation_id: str | None = None
    incognito: bool = False
    created_at: int
    last_page: int | None = None
    total_pages: int | None = None
    reading_theme: str | None = None


class FileDetailResponse(FileInfoResponse):
    extracted_text: str = ""


class ExportFileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="Document", min_length=1, max_length=200)
    content: str = Field(default="", max_length=500_000)
    format: ExportFormat = "docx"
    filename: str | None = Field(default=None, max_length=160)
    data_json: str | None = Field(default=None, max_length=500_000)
    slides_content: str | None = Field(default=None, max_length=500_000)
    theme: Literal["dark", "light"] = "dark"
    template_id: str | None = Field(default=None, max_length=64)
    paper_tone: (
        Literal["light", "sepia", "dark", "midnight", "original", "warm", "parchment"] | None
    ) = None
    font_size_px: float | None = Field(default=None, ge=11.0, le=28.0)
    line_height: float | None = Field(default=None, ge=1.2, le=2.3)
    conversation_id: str | None = Field(default=None, max_length=100)
    incognito: bool = False


class ExportConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["docx", "pdf", "md", "json", "txt"] = "docx"


class SaveMarkdownFileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(default="untitled.md", min_length=1, max_length=160)
    content: str = Field(default="", max_length=500_000)
    conversation_id: str | None = Field(default=None, max_length=100)
    incognito: bool = False


class UpdateFileContentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(default="", max_length=500_000)
    filename: str | None = Field(default=None, min_length=1, max_length=160)


class PdfOutlineItemResponse(BaseModel):
    title: str
    page: int
    level: int = 0


class PdfPageMarkdownResponse(BaseModel):
    page: int
    markdown: str
    word_count: int = 0
    is_image_page: bool = False


class PdfReadingStateResponse(BaseModel):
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


class PdfBookmarkResponse(BaseModel):
    id: str
    file_id: str
    page: int
    label: str = ""
    color: PdfAccentColor = "amber"
    created_at: int


class PdfNoteResponse(BaseModel):
    id: str
    file_id: str
    page: int = 0
    title: str = ""
    content: str = ""
    quote: str = ""
    color: PdfAccentColor = "amber"
    kind: PdfNoteKind = "note"
    pinned: bool = False
    created_at: int
    updated_at: int


class PdfInfoResponse(BaseModel):
    file_id: str
    filename: str
    title: str = ""
    author: str = ""
    total_pages: int = 0
    page_aspect_ratio: float = 0.7727
    has_renderer: bool = False
    outline: list[PdfOutlineItemResponse] = Field(default_factory=list)
    pages: list[PdfPageMarkdownResponse] = Field(default_factory=list)
    state: PdfReadingStateResponse
    bookmarks: list[PdfBookmarkResponse] = Field(default_factory=list)
    notes: list[PdfNoteResponse] = Field(default_factory=list)


class PdfPageTextResponse(BaseModel):
    page: int
    total_pages: int
    text: str
    word_count: int


class PdfSearchMatchResponse(BaseModel):
    page: int
    snippet: str
    count: int


class PdfSearchResponse(BaseModel):
    query: str
    total_hits: int
    matches: list[PdfSearchMatchResponse] = Field(default_factory=list)


class UpdatePdfStateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    last_page: int | None = Field(default=None, ge=1, le=50_000)
    total_pages: int | None = Field(default=None, ge=0, le=50_000)
    scroll_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    zoom: float | None = Field(default=None, ge=0.5, le=2.5)
    theme: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    paper_tone: PdfPaperTone | None = None
    notebook_paper: PdfNotebookPaper | None = None
    cover_solo: bool | None = None
    reading_seconds_delta: int = Field(default=0, ge=0, le=3600)


class CreatePdfBookmarkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1, le=50_000)
    label: str = Field(default="", max_length=160)
    color: PdfAccentColor = "amber"


class CreatePdfNoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int = Field(default=0, ge=0, le=50_000)
    title: str = Field(default="", max_length=160)
    content: str = Field(default="", max_length=20_000)
    quote: str = Field(default="", max_length=4_000)
    color: PdfAccentColor = "amber"
    kind: PdfNoteKind = "note"
    pinned: bool = False


class UpdatePdfNoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int | None = Field(default=None, ge=0, le=50_000)
    title: str | None = Field(default=None, max_length=160)
    content: str | None = Field(default=None, max_length=20_000)
    quote: str | None = Field(default=None, max_length=4_000)
    color: PdfAccentColor | None = None
    kind: PdfNoteKind | None = None
    pinned: bool | None = None


class ExportPdfNotesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    save_to_files: bool = True


class ExportPdfNotesResponse(BaseModel):
    markdown: str
    filename: str
    file: FileInfoResponse | None = None


def _get_pdf_study_store(request: Request) -> PdfStudyStore:
    store: PdfStudyStore | None = getattr(request.app.state, "pdf_study_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PdfStudyStore is not initialized.",
        )
    return store


def _state_to_resp(st: PdfReadingState) -> PdfReadingStateResponse:
    return PdfReadingStateResponse(
        file_id=st.file_id,
        last_page=st.last_page,
        total_pages=st.total_pages,
        scroll_ratio=st.scroll_ratio,
        zoom=st.zoom,
        theme=st.theme,
        paper_tone=st.paper_tone,
        notebook_paper=st.notebook_paper,
        cover_solo=st.cover_solo,
        reading_seconds=st.reading_seconds,
        updated_at=st.updated_at,
    )


def _bm_to_resp(bm: PdfBookmark) -> PdfBookmarkResponse:
    return PdfBookmarkResponse(
        id=bm.id,
        file_id=bm.file_id,
        page=bm.page,
        label=bm.label,
        color=bm.color,
        created_at=bm.created_at,
    )


def _note_to_resp(note: PdfNote) -> PdfNoteResponse:
    return PdfNoteResponse(
        id=note.id,
        file_id=note.file_id,
        page=note.page,
        title=note.title,
        content=note.content,
        quote=note.quote,
        color=note.color,
        kind=note.kind,
        pinned=note.pinned,
        created_at=note.created_at,
        updated_at=note.updated_at,
    )


async def _require_pdf_record(request: Request, file_id: str) -> StoredFileRecord:
    store = _get_file_store(request)
    rec = await store.get(file_id)
    if rec is None or not rec.storage_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF file not found")
    if rec.file_format != "pdf" and not rec.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="File is not a PDF document.",
        )
    return rec


def _get_file_store(request: Request) -> FileStore:
    store: FileStore | None = getattr(request.app.state, "file_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FileStore is not initialized.",
        )
    return store


def _to_info(
    rec: StoredFileRecord,
    *,
    pdf_state: PdfReadingState | None = None,
) -> FileInfoResponse:
    preview = " ".join(rec.extracted_text.split())[:240]
    return FileInfoResponse(
        id=rec.id,
        filename=rec.filename,
        mime_type=rec.mime_type,
        size_bytes=rec.size_bytes,
        size_label=format_size_bytes(rec.size_bytes),
        kind=rec.kind,
        file_format=rec.file_format,
        summary=rec.summary,
        preview_text=preview,
        download_url=rec.download_url,
        conversation_id=rec.conversation_id,
        incognito=rec.incognito,
        created_at=rec.created_at,
        last_page=pdf_state.last_page if pdf_state else None,
        total_pages=pdf_state.total_pages if (pdf_state and pdf_state.total_pages > 0) else None,
        reading_theme=pdf_state.theme if pdf_state else None,
    )


@router.post("/files/upload", response_model=FileInfoResponse, status_code=status.HTTP_201_CREATED)
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    conversation_id: str | None = Form(default=None),
    incognito: bool = Form(default=False),
) -> FileInfoResponse:
    """Upload a local document, spreadsheet, presentation, PDF, code/text file, or image."""
    store = _get_file_store(request)
    raw = await file.read()
    if len(raw) > store.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds {store.max_upload_bytes // (1024 * 1024)} MB upload limit.",
        )
    try:
        rec = await store.save_upload(
            filename=file.filename or "upload.bin",
            raw=raw,
            mime_type=file.content_type,
            conversation_id=conversation_id or None,
            incognito=incognito,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("File upload failed for filename=%s", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload failed: {type(exc).__name__}: {exc}",
        ) from exc
    return _to_info(rec)


@router.get("/files", response_model=list[FileInfoResponse])
async def list_files(
    request: Request,
    kind: FileKind | None = Query(default=None),
    conversation_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[FileInfoResponse]:
    """List uploaded files and exported documents (newest first)."""
    store = _get_file_store(request)
    items = await store.list_files(kind=kind, conversation_id=conversation_id, limit=limit)
    pdf_store: PdfStudyStore | None = getattr(request.app.state, "pdf_study_store", None)
    states = await pdf_store.list_all_states() if pdf_store is not None else {}
    return [_to_info(rec, pdf_state=states.get(rec.id)) for rec in items]


@router.post("/files/export", response_model=FileInfoResponse, status_code=status.HTTP_201_CREATED)
async def export_file(request: Request, body: ExportFileRequest) -> FileInfoResponse:
    """Generate a refined exported file (DOCX, XLSX, PPTX, PDF, MD, CSV, JSON, TXT)."""
    store = _get_file_store(request)
    if not (
        body.content.strip()
        or (body.data_json and body.data_json.strip())
        or (body.slides_content and body.slides_content.strip())
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide non-empty content, data_json, or slides_content to export.",
        )
    template_spec = None
    if body.template_id and body.template_id.strip():
        registry = getattr(request.app.state, "template_registry", None)
        if registry is not None:
            template_spec = registry.get_template(body.template_id.strip())
    try:
        exported = await anyio.to_thread.run_sync(
            lambda: export_document_by_format(
                fmt=body.format,
                title=body.title,
                content=body.content,
                filename=body.filename or "",
                data_json=body.data_json,
                slides_content=body.slides_content,
                theme=body.theme,
                template=template_spec,
                paper_tone=body.paper_tone,
                font_size_px=body.font_size_px,
                line_height=body.line_height,
            )
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Document export failed for format=%s", body.format)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Export failed ({body.format}): {type(exc).__name__}: {exc}",
        ) from exc

    rec = await store.save_export(
        filename=exported.filename,
        raw=exported.content_bytes,
        mime_type=exported.mime_type,
        file_format=exported.file_format,
        summary=exported.summary,
        extracted_text=exported.extracted_text,
        conversation_id=body.conversation_id or None,
        incognito=body.incognito,
    )
    return _to_info(rec)


@router.post(
    "/conversations/{conversation_id}/export",
    response_model=FileInfoResponse,
    status_code=status.HTTP_201_CREATED,
)
async def export_conversation(
    request: Request,
    conversation_id: str,
    body: ExportConversationRequest,
) -> FileInfoResponse:
    """Export an entire conversation transcript cleanly to DOCX, PDF, MD, JSON, or TXT."""
    store = _get_file_store(request)
    repo: Repository = request.app.state.repo
    detail = await repo.get_conversation_detail(conversation_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    md_parts: list[str] = []
    for msg in detail.messages:
        if msg.role not in ("user", "assistant"):
            continue
        text = "\n".join(p.text for p in msg.parts if isinstance(p, TextPart)).strip()
        if not text:
            continue
        speaker = "User" if msg.role == "user" else f"Assistant ({msg.model or 'local'})"
        md_parts.append(f"## {speaker}\n\n{text}")
    transcript_md = "\n\n---\n\n".join(md_parts) or "(Empty conversation)"

    exported = await anyio.to_thread.run_sync(
        lambda: export_document_by_format(
            fmt=body.format,
            title=detail.title or "Conversation Export",
            content=transcript_md,
        )
    )
    rec = await store.save_export(
        filename=exported.filename,
        raw=exported.content_bytes,
        mime_type=exported.mime_type,
        file_format=exported.file_format,
        summary=exported.summary,
        extracted_text=exported.extracted_text,
        conversation_id=None if detail.incognito else detail.id,
        incognito=detail.incognito,
    )
    return _to_info(rec)


@router.post(
    "/files/markdown", response_model=FileInfoResponse, status_code=status.HTTP_201_CREATED
)
async def create_markdown_file(
    request: Request,
    body: SaveMarkdownFileRequest,
) -> FileInfoResponse:
    """Create and persist a new Markdown (.md) file in the local Files library."""
    store = _get_file_store(request)
    fname = body.filename.strip()
    if not fname.lower().endswith((".md", ".markdown", ".txt")):
        fname = f"{fname}.md"
    raw = (body.content or "\n").encode("utf-8")
    try:
        rec = await store.save_upload(
            filename=fname,
            raw=raw,
            mime_type="text/markdown",
            conversation_id=body.conversation_id or None,
            incognito=body.incognito,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    return _to_info(rec)


_BINARY_DOC_EXTS = (
    ".docx",
    ".xlsx",
    ".pptx",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
)
_PLAIN_TEXT_EXTS = (
    ".md",
    ".markdown",
    ".txt",
    ".json",
    ".csv",
    ".tsv",
    ".yaml",
    ".yml",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".html",
    ".css",
    ".sql",
    ".sh",
    ".xml",
    ".toml",
)


@router.get("/files/{file_id}", response_model=FileDetailResponse)
async def get_file(request: Request, file_id: str) -> FileDetailResponse:
    """Return full file metadata and clean extracted/raw text for viewing or editing."""
    store = _get_file_store(request)
    rec = await store.get(file_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

    lower_name = rec.filename.lower()
    is_binary_doc = rec.file_format in (
        "docx",
        "xlsx",
        "pptx",
        "pdf",
        "image",
    ) or lower_name.endswith(_BINARY_DOC_EXTS)
    full_text = rec.extracted_text

    if rec.storage_path.exists():
        try:
            raw_bytes = await anyio.to_thread.run_sync(rec.storage_path.read_bytes)
            looks_like_zip_or_pdf = raw_bytes.startswith((b"PK\x03\x04", b"%PDF-"))
            if is_binary_doc or looks_like_zip_or_pdf:
                # Never decode binary OOXML/PDF bytes as raw UTF-8; re-extract cleanly if needed
                needs_reextract = (
                    not full_text.strip()
                    or full_text.startswith("PK")
                    or "\x00" in full_text[:200]
                    or rec.file_format in ("docx", "xlsx", "pptx")
                )
                if needs_reextract and rec.file_format != "image":
                    re_extracted = await anyio.to_thread.run_sync(
                        lambda: extract_uploaded_file(
                            filename=rec.filename,
                            raw=raw_bytes,
                            mime_type=rec.mime_type,
                        )
                    )
                    if re_extracted.extracted_text.strip():
                        full_text = re_extracted.extracted_text
            elif rec.file_format in (
                "md",
                "txt",
                "json",
                "csv",
                "tsv",
                "code",
            ) or lower_name.endswith(_PLAIN_TEXT_EXTS):
                full_text = raw_bytes.decode("utf-8", errors="replace")
        except Exception:
            pass

    base = _to_info(rec)
    return FileDetailResponse(**base.model_dump(), extracted_text=full_text)


@router.put("/files/{file_id}/content", response_model=FileInfoResponse)
async def update_file_content(
    request: Request,
    file_id: str,
    body: UpdateFileContentRequest,
) -> FileInfoResponse:
    """Save edited Markdown/text content back to an existing file in the Files library."""
    store = _get_file_store(request)
    try:
        updated = await store.update_text_file(
            file_id,
            content=body.content,
            filename=body.filename,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    return _to_info(updated)


@router.get("/files/{file_id}/content")
async def download_file_content(
    request: Request,
    file_id: str,
    inline: bool = Query(default=False),
) -> FileResponse:
    """Stream the stored uploaded or exported file bytes directly for download or inline preview."""
    store = _get_file_store(request)
    rec = await store.get(file_id)
    if rec is None or not rec.storage_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File content not found")
    disposition = (
        "inline"
        if (inline and rec.file_format in ("image", "pdf", "txt", "md", "json", "csv", "code"))
        else "attachment"
    )
    return FileResponse(
        path=rec.storage_path,
        media_type=rec.mime_type,
        filename=rec.filename,
        content_disposition_type=disposition,
    )


@router.delete("/files/{file_id}")
async def delete_file(request: Request, file_id: str) -> dict[str, object]:
    """Delete a stored upload or exported document from disk and SQLite."""
    store = _get_file_store(request)
    ok = await store.delete(file_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")
    return {"ok": True, "deleted": file_id}


# ---------------------------------------------------------------------------
# PDF Book & Study Studio Endpoints
# ---------------------------------------------------------------------------


@router.get("/files/{file_id}/pdf/info", response_model=PdfInfoResponse)
async def get_pdf_info(request: Request, file_id: str) -> PdfInfoResponse:
    """Inspect PDF metadata/outline, extract page-anchored Markdown, and return study state."""
    rec = await _require_pdf_record(request, file_id)
    store = _get_file_store(request)
    study = _get_pdf_study_store(request)
    meta = await anyio.to_thread.run_sync(lambda: inspect_pdf(rec.storage_path))
    pages_md = await anyio.to_thread.run_sync(
        lambda: extract_pdf_pages_markdown(
            rec.storage_path,
            file_id=rec.id,
            cache_dir=store.pdf_cache_dir,
            outline=meta.outline,
            has_renderer=meta.has_renderer,
        )
    )
    state = await study.get_state(file_id)
    if meta.total_pages > 0 and state.total_pages != meta.total_pages:
        state = await study.upsert_state(file_id, total_pages=meta.total_pages)
    bookmarks = await study.list_bookmarks(file_id)
    notes = await study.list_notes(file_id)
    return PdfInfoResponse(
        file_id=rec.id,
        filename=rec.filename,
        title=meta.title or rec.filename.rsplit(".", 1)[0],
        author=meta.author,
        total_pages=meta.total_pages,
        page_aspect_ratio=meta.page_aspect_ratio,
        has_renderer=meta.has_renderer,
        outline=[
            PdfOutlineItemResponse(title=o.title, page=o.page, level=o.level) for o in meta.outline
        ],
        pages=[
            PdfPageMarkdownResponse(
                page=p.page,
                markdown=p.markdown,
                word_count=p.word_count,
                is_image_page=p.is_image_page,
            )
            for p in pages_md
        ],
        state=_state_to_resp(state),
        bookmarks=[_bm_to_resp(b) for b in bookmarks],
        notes=[_note_to_resp(n) for n in notes],
    )


@router.get("/files/{file_id}/pdf/pages/{page}/render")
async def render_pdf_page_image(
    request: Request,
    file_id: str,
    page: int,
    dpi: int = Query(default=144, ge=72, le=216),
) -> FileResponse:
    """Render a 1-based PDF page as a cached crisp PNG image for Book / Notebook / Scroll modes."""
    rec = await _require_pdf_record(request, file_id)
    store = _get_file_store(request)
    try:
        png_path = await anyio.to_thread.run_sync(
            lambda: render_pdf_page(
                rec.storage_path,
                store.pdf_cache_dir,
                rec.id,
                page,
                dpi=dpi,
            )
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FileResponse(
        path=png_path,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/files/{file_id}/pdf/pages/{page}/text", response_model=PdfPageTextResponse)
async def get_pdf_page_text(
    request: Request,
    file_id: str,
    page: int,
) -> PdfPageTextResponse:
    """Extract clean text for a single 1-based PDF page (for quoting, copying, or Ask AI)."""
    rec = await _require_pdf_record(request, file_id)
    try:
        text, total_pages = await anyio.to_thread.run_sync(
            lambda: extract_pdf_page_text(rec.storage_path, page)
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return PdfPageTextResponse(
        page=page,
        total_pages=total_pages,
        text=text,
        word_count=len(text.split()),
    )


@router.get("/files/{file_id}/pdf/search", response_model=PdfSearchResponse)
async def search_pdf_document(
    request: Request,
    file_id: str,
    q: str = Query(min_length=1, max_length=200),
    limit: int = Query(default=60, ge=1, le=200),
) -> PdfSearchResponse:
    """Search across all pages of a stored PDF and return page-numbered snippet hits."""
    rec = await _require_pdf_record(request, file_id)
    matches = await anyio.to_thread.run_sync(
        lambda: search_pdf_pages(rec.storage_path, q, max_hits=limit)
    )
    total_hits = sum(m.count for m in matches)
    return PdfSearchResponse(
        query=q.strip(),
        total_hits=total_hits,
        matches=[
            PdfSearchMatchResponse(page=m.page, snippet=m.snippet, count=m.count) for m in matches
        ],
    )


@router.put("/files/{file_id}/pdf/state", response_model=PdfReadingStateResponse)
async def update_pdf_reading_state(
    request: Request,
    file_id: str,
    body: UpdatePdfStateRequest,
) -> PdfReadingStateResponse:
    """Persist the user's last-read page, scroll ratio, zoom, reading theme, and study time."""
    await _require_pdf_record(request, file_id)
    study = _get_pdf_study_store(request)
    updated = await study.upsert_state(
        file_id,
        last_page=body.last_page,
        total_pages=body.total_pages,
        scroll_ratio=body.scroll_ratio,
        zoom=body.zoom,
        theme=body.theme,
        paper_tone=body.paper_tone,
        notebook_paper=body.notebook_paper,
        cover_solo=body.cover_solo,
        reading_seconds_delta=body.reading_seconds_delta,
    )
    return _state_to_resp(updated)


@router.post(
    "/files/{file_id}/pdf/bookmarks",
    response_model=PdfBookmarkResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_pdf_bookmark(
    request: Request,
    file_id: str,
    body: CreatePdfBookmarkRequest,
) -> PdfBookmarkResponse:
    """Add a color-coded bookmark on a specific PDF page."""
    await _require_pdf_record(request, file_id)
    study = _get_pdf_study_store(request)
    bm = await study.add_bookmark(file_id, page=body.page, label=body.label, color=body.color)
    return _bm_to_resp(bm)


@router.delete("/files/{file_id}/pdf/bookmarks/{bookmark_id}")
async def delete_pdf_bookmark(
    request: Request,
    file_id: str,
    bookmark_id: str,
) -> dict[str, object]:
    """Delete a bookmark from a PDF."""
    await _require_pdf_record(request, file_id)
    study = _get_pdf_study_store(request)
    ok = await study.delete_bookmark(file_id, bookmark_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Bookmark not found")
    return {"ok": True, "deleted": bookmark_id}


@router.post(
    "/files/{file_id}/pdf/notes",
    response_model=PdfNoteResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_pdf_note(
    request: Request,
    file_id: str,
    body: CreatePdfNoteRequest,
) -> PdfNoteResponse:
    """Create a page-linked (page >= 1) or book-wide (page == 0) study note or highlight."""
    await _require_pdf_record(request, file_id)
    if not (body.content.strip() or body.quote.strip() or body.title.strip()):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide note content, quote, or title.",
        )
    study = _get_pdf_study_store(request)
    note = await study.create_note(
        file_id,
        page=body.page,
        title=body.title,
        content=body.content,
        quote=body.quote,
        color=body.color,
        kind=body.kind,
        pinned=body.pinned,
    )
    return _note_to_resp(note)


@router.patch("/files/{file_id}/pdf/notes/{note_id}", response_model=PdfNoteResponse)
async def update_pdf_note(
    request: Request,
    file_id: str,
    note_id: str,
    body: UpdatePdfNoteRequest,
) -> PdfNoteResponse:
    """Edit an existing PDF study note (content, quote, pin state, color, or page)."""
    await _require_pdf_record(request, file_id)
    study = _get_pdf_study_store(request)
    updated = await study.update_note(
        file_id,
        note_id,
        page=body.page,
        title=body.title,
        content=body.content,
        quote=body.quote,
        color=body.color,
        kind=body.kind,
        pinned=body.pinned,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
    return _note_to_resp(updated)


@router.delete("/files/{file_id}/pdf/notes/{note_id}")
async def delete_pdf_note(
    request: Request,
    file_id: str,
    note_id: str,
) -> dict[str, object]:
    """Delete a PDF study note."""
    await _require_pdf_record(request, file_id)
    study = _get_pdf_study_store(request)
    ok = await study.delete_note(file_id, note_id)
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
    return {"ok": True, "deleted": note_id}


@router.post("/files/{file_id}/pdf/export-notes", response_model=ExportPdfNotesResponse)
async def export_pdf_study_notes(
    request: Request,
    file_id: str,
    body: ExportPdfNotesRequest,
) -> ExportPdfNotesResponse:
    """Export all bookmarks, highlights, and page-linked notes for a PDF into clean Markdown."""
    rec = await _require_pdf_record(request, file_id)
    store = _get_file_store(request)
    study = _get_pdf_study_store(request)
    meta = await anyio.to_thread.run_sync(lambda: inspect_pdf(rec.storage_path))
    state = await study.get_state(file_id)
    bookmarks = await study.list_bookmarks(file_id)
    notes = await study.list_notes(file_id)
    md = export_study_markdown(
        title=meta.title or rec.filename.rsplit(".", 1)[0],
        filename=rec.filename,
        state=state,
        bookmarks=bookmarks,
        notes=notes,
    )
    stem = rec.filename.rsplit(".", 1)[0]
    out_filename = f"{stem}_study_notes.md"
    saved_info: FileInfoResponse | None = None
    if body.save_to_files:
        saved = await store.save_export(
            filename=out_filename,
            raw=md.encode("utf-8"),
            mime_type="text/markdown",
            file_format="md",
            summary=(
                f"Study notes for {rec.filename} ({len(bookmarks)} bookmarks, {len(notes)} notes)"
            ),
            extracted_text=md,
            conversation_id=rec.conversation_id,
            incognito=rec.incognito,
        )
        saved_info = _to_info(saved)
    return ExportPdfNotesResponse(markdown=md, filename=out_filename, file=saved_info)
