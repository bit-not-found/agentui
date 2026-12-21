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


def _get_file_store(request: Request) -> FileStore:
    store: FileStore | None = getattr(request.app.state, "file_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FileStore is not initialized.",
        )
    return store


def _to_info(rec: StoredFileRecord) -> FileInfoResponse:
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
    return [_to_info(rec) for rec in items]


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
