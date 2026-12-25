"""Local FileStore for uploaded attachments and refined exported documents."""

from __future__ import annotations

import base64
import hashlib
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anyio

from core.files.extractor import extract_uploaded_file
from core.store.db import Database

FileKind = Literal["upload", "export"]

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


@dataclass(frozen=True)
class StoredFileRecord:
    """Persisted local file record (upload or generated document export)."""

    id: str
    filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    kind: FileKind
    file_format: str
    storage_path: Path
    extracted_text: str
    summary: str
    conversation_id: str | None
    incognito: bool
    created_at: int

    @property
    def download_url(self) -> str:
        return f"/api/files/{self.id}/content"


def sanitize_filename(name: str, *, fallback: str = "file.bin") -> str:
    """Return a safe single-segment filename with no directory traversal."""
    base = Path(name or "").name.strip()
    if not base or base in (".", ".."):
        return fallback
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    return cleaned[:120]


def format_size_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


class FileStore:
    """Manages local upload/export binaries on disk and indexed metadata in SQLite."""

    def __init__(self, db: Database, files_dir: Path, *, max_upload_mb: int = 25) -> None:
        self._db = db
        self._root = files_dir.expanduser().resolve()
        self._uploads_dir = self._root / "uploads"
        self._exports_dir = self._root / "exports"
        self._max_bytes = max(1, max_upload_mb) * 1024 * 1024
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        self._exports_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    @property
    def pdf_cache_dir(self) -> Path:
        return self._root / ".pdf_cache"

    @property
    def max_upload_bytes(self) -> int:
        return self._max_bytes

    def _row_to_record(self, row: object) -> StoredFileRecord:
        return StoredFileRecord(
            id=str(row["id"]),  # type: ignore[index]
            filename=str(row["filename"]),  # type: ignore[index]
            mime_type=str(row["mime_type"]),  # type: ignore[index]
            size_bytes=int(row["size_bytes"]),  # type: ignore[index]
            sha256=str(row["sha256"]),  # type: ignore[index]
            kind=str(row["kind"]),  # type: ignore[index,arg-type]
            file_format=str(row["file_format"]),  # type: ignore[index]
            storage_path=Path(str(row["storage_path"])),  # type: ignore[index]
            extracted_text=str(row["extracted_text"] or ""),  # type: ignore[index]
            summary=str(row["summary"] or ""),  # type: ignore[index]
            conversation_id=row["conversation_id"],  # type: ignore[index]
            incognito=bool(row["incognito"]),  # type: ignore[index]
            created_at=int(row["created_at"]),  # type: ignore[index]
        )

    async def _resolve_valid_conversation_id(self, conversation_id: str | None) -> str | None:
        """Ensure FK safety: return `conversation_id` only if that conversation exists."""
        if not conversation_id or not conversation_id.strip():
            return None
        cur = await self._db.conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?",
            (conversation_id.strip(),),
        )
        row = await cur.fetchone()
        return conversation_id.strip() if row is not None else None

    async def save_upload(
        self,
        *,
        filename: str,
        raw: bytes,
        mime_type: str | None = None,
        conversation_id: str | None = None,
        incognito: bool = False,
    ) -> StoredFileRecord:
        """Validate, extract text/structure, store on disk, and record an uploaded file."""
        if not raw:
            raise ValueError("Uploaded file is empty.")
        if len(raw) > self._max_bytes:
            raise ValueError(
                f"File exceeds maximum allowed size ({self._max_bytes // (1024 * 1024)} MB)."
            )

        safe_name = sanitize_filename(filename, fallback="upload.bin")
        extracted = await anyio.to_thread.run_sync(
            lambda: extract_uploaded_file(filename=safe_name, raw=raw, mime_type=mime_type)
        )
        file_id = f"file_{uuid.uuid4().hex[:14]}"
        digest = hashlib.sha256(raw).hexdigest()
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = (self._uploads_dir / f"{file_id}_{safe_name}").resolve()
        if self._uploads_dir not in dest.parents:
            raise PermissionError("Invalid upload destination path")
        await anyio.to_thread.run_sync(dest.write_bytes, raw)

        valid_conv_id = await self._resolve_valid_conversation_id(conversation_id)
        now_ms = int(time.time() * 1000)
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO stored_files (
                    id, filename, mime_type, size_bytes, sha256, kind, file_format,
                    storage_path, extracted_text, summary, conversation_id, incognito, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_id,
                    safe_name,
                    extracted.mime_type,
                    len(raw),
                    digest,
                    "upload",
                    extracted.file_format,
                    str(dest),
                    extracted.extracted_text,
                    extracted.summary,
                    valid_conv_id,
                    1 if incognito else 0,
                    now_ms,
                ),
            )
            await self._db.conn.commit()
        return StoredFileRecord(
            id=file_id,
            filename=safe_name,
            mime_type=extracted.mime_type,
            size_bytes=len(raw),
            sha256=digest,
            kind="upload",
            file_format=extracted.file_format,
            storage_path=dest,
            extracted_text=extracted.extracted_text,
            summary=extracted.summary,
            conversation_id=valid_conv_id,
            incognito=incognito,
            created_at=now_ms,
        )

    async def save_export(
        self,
        *,
        filename: str,
        raw: bytes,
        mime_type: str,
        file_format: str,
        summary: str = "",
        extracted_text: str = "",
        conversation_id: str | None = None,
        incognito: bool = False,
    ) -> StoredFileRecord:
        """Persist a newly generated/exported document and record metadata in SQLite."""
        safe_name = sanitize_filename(filename, fallback=f"export.{file_format}")
        file_id = f"file_{uuid.uuid4().hex[:14]}"
        digest = hashlib.sha256(raw).hexdigest()
        self._exports_dir.mkdir(parents=True, exist_ok=True)
        dest = (self._exports_dir / f"{file_id}_{safe_name}").resolve()
        if self._exports_dir not in dest.parents:
            raise PermissionError("Invalid export destination path")
        await anyio.to_thread.run_sync(dest.write_bytes, raw)

        valid_conv_id = await self._resolve_valid_conversation_id(conversation_id)
        now_ms = int(time.time() * 1000)
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO stored_files (
                    id, filename, mime_type, size_bytes, sha256, kind, file_format,
                    storage_path, extracted_text, summary, conversation_id, incognito, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_id,
                    safe_name,
                    mime_type,
                    len(raw),
                    digest,
                    "export",
                    file_format,
                    str(dest),
                    extracted_text[:20_000],
                    summary,
                    valid_conv_id,
                    1 if incognito else 0,
                    now_ms,
                ),
            )
            await self._db.conn.commit()
        return StoredFileRecord(
            id=file_id,
            filename=safe_name,
            mime_type=mime_type,
            size_bytes=len(raw),
            sha256=digest,
            kind="export",
            file_format=file_format,
            storage_path=dest,
            extracted_text=extracted_text[:20_000],
            summary=summary,
            conversation_id=valid_conv_id,
            incognito=incognito,
            created_at=now_ms,
        )

    async def update_text_file(
        self,
        file_id: str,
        *,
        content: str,
        filename: str | None = None,
    ) -> StoredFileRecord | None:
        """Overwrite a stored Markdown/text file on disk and refresh its SQLite metadata."""
        rec = await self.get(file_id)
        if rec is None:
            return None
        raw = content.encode("utf-8")
        if len(raw) > self._max_bytes:
            raise ValueError(
                f"File exceeds maximum allowed size ({self._max_bytes // (1024 * 1024)} MB)."
            )
        new_name = sanitize_filename(filename, fallback=rec.filename) if filename else rec.filename
        dest = rec.storage_path.resolve()
        if self._root not in dest.parents:
            raise PermissionError("Invalid file update path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        await anyio.to_thread.run_sync(dest.write_bytes, raw)

        digest = hashlib.sha256(raw).hexdigest()
        words = len(content.split())
        lines = len(content.splitlines())
        summary = f"{lines} lines, {words} words"
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                UPDATE stored_files
                SET filename = ?, size_bytes = ?, sha256 = ?, extracted_text = ?, summary = ?
                WHERE id = ?
                """,
                (new_name, len(raw), digest, content[:500_000], summary, file_id),
            )
            await self._db.conn.commit()
        return await self.get(file_id)

    async def get(self, file_id: str) -> StoredFileRecord | None:
        cur = await self._db.conn.execute("SELECT * FROM stored_files WHERE id = ?", (file_id,))
        row = await cur.fetchone()
        return self._row_to_record(row) if row is not None else None

    async def list_files(
        self,
        *,
        kind: FileKind | None = None,
        conversation_id: str | None = None,
        include_incognito: bool = False,
        limit: int = 100,
    ) -> list[StoredFileRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if not include_incognito:
            clauses.append("incognito = 0")
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if conversation_id is not None:
            clauses.append("conversation_id = ?")
            params.append(conversation_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 500)))
        cur = await self._db.conn.execute(
            f"SELECT * FROM stored_files {where} ORDER BY created_at DESC LIMIT ?",
            tuple(params),
        )
        rows = await cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    async def delete(self, file_id: str) -> bool:
        rec = await self.get(file_id)
        if rec is None:
            return False
        try:
            resolved = rec.storage_path.resolve()
            if self._root in resolved.parents and resolved.exists():
                resolved.unlink()
        except Exception:
            pass
        async with self._db.write_lock:
            await self._db.conn.execute("DELETE FROM stored_files WHERE id = ?", (file_id,))
            await self._db.conn.commit()
        from core.files.pdf_studio import clear_pdf_render_cache

        clear_pdf_render_cache(self.pdf_cache_dir, file_id)
        return True

    async def purge_incognito_files(self) -> int:
        cur = await self._db.conn.execute("SELECT * FROM stored_files WHERE incognito = 1")
        rows = await cur.fetchall()
        count = 0
        for row in rows:
            rec = self._row_to_record(row)
            try:
                resolved = rec.storage_path.resolve()
                if self._root in resolved.parents and resolved.exists():
                    resolved.unlink()
            except Exception:
                pass
            count += 1
        if count:
            async with self._db.write_lock:
                await self._db.conn.execute("DELETE FROM stored_files WHERE incognito = 1")
                await self._db.conn.commit()
        return count

    def read_image_base64(self, rec: StoredFileRecord) -> str | None:
        if rec.file_format != "image" or not rec.storage_path.exists():
            return None
        try:
            return base64.b64encode(rec.storage_path.read_bytes()).decode("ascii")
        except Exception:
            return None
