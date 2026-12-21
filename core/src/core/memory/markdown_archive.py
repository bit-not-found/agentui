"""Website-to-Markdown offline knowledge archiver.

Transforms crawled websites (`ExtractedPage`) into clean, self-contained Markdown
documents with YAML frontmatter, Table of Contents, structured headings, and key
references stored permanently under `<knowledge_dir>/pages/<domain>/<slug>.md`.
"""

from __future__ import annotations

import datetime
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import anyio
import yaml

from core.rag.extractor import ExtractedPage

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class ArchivedMarkdownPage:
    """Metadata and rendered Markdown for an offline archived webpage."""

    url: str
    domain: str
    title: str
    markdown_path: Path
    relative_path: str
    markdown_text: str
    content_hash: str
    word_count: int


def _safe_slug(text: str, max_len: int = 56) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", text.lower()).strip("-")
    if not cleaned:
        return "page"
    return cleaned[:max_len].strip("-") or "page"


def _safe_domain_dir(domain: str) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", domain.lower()).strip("-")
    return cleaned[:64] or "web"


def page_to_markdown(page: ExtractedPage, *, fetched_at_iso: str | None = None) -> str:
    """Transform an ExtractedPage into a richly accessible offline Markdown document."""
    ts_iso = fetched_at_iso or datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    frontmatter_data: dict[str, object] = {
        "url": page.url,
        "title": page.title,
        "domain": page.domain,
        "fetched_at": ts_iso,
        "word_count": page.word_count,
        "section_count": len(page.sections),
        "outline_count": len(page.outline),
    }
    if page.published_at:
        frontmatter_data["published_at"] = page.published_at

    fm_yaml = yaml.safe_dump(
        frontmatter_data,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).strip()

    lines: list[str] = [
        "---",
        fm_yaml,
        "---",
        "",
        f"# {page.title}",
        "",
        f"> Source: <{page.url}>",
    ]
    if page.published_at:
        lines.append(f"> Published: {page.published_at} | Archived: {ts_iso}")
    else:
        lines.append(f"> Archived: {ts_iso}")
    lines.append("")

    if len(page.outline) >= 5:
        lines.append("## Outline")
        lines.append("")
        for idx, heading in enumerate(page.outline, 1):
            lines.append(f"{idx}. {heading}")
        lines.append("")

    if page.sections:
        for sec in page.sections:
            heading = sec.heading.strip()
            body = sec.text.strip()
            if not body:
                continue
            if heading and heading.lower() != page.title.lower():
                lines.append(f"## {heading}")
                lines.append("")
            lines.append(body)
            lines.append("")
    elif page.text.strip():
        lines.append(page.text.strip())
        lines.append("")

    if page.links:
        seen: set[str] = set()
        link_lines: list[str] = []
        for lk in page.links:
            if lk.url in seen or not lk.text.strip():
                continue
            seen.add(lk.url)
            link_lines.append(f"- [{lk.text.strip()}]({lk.url})")
            if len(link_lines) >= 20:
                break
        if link_lines:
            lines.append("## Key Links")
            lines.append("")
            lines.extend(link_lines)
            lines.append("")

    return "\n".join(lines).strip() + "\n"


class MarkdownArchive:
    """Manages the local offline Markdown knowledge archive under `<knowledge_dir>`."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.expanduser().resolve()
        self._pages_dir = self._root / "pages"

    @property
    def root(self) -> Path:
        return self._root

    def _target_path_for(self, url: str, title: str) -> Path:
        parsed = urlparse(url)
        domain = (parsed.hostname or "web").removeprefix("www.")
        path_tail = parsed.path.rstrip("/").split("/")[-1] if parsed.path else ""
        slug_base = _safe_slug(path_tail or title or domain)
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
        domain_dir = _safe_domain_dir(domain)
        target = (self._pages_dir / domain_dir / f"{slug_base}-{url_hash}.md").resolve()
        # Guard strictly against any path traversal outside pages_dir
        if self._pages_dir.resolve() not in target.parents:
            target = self._pages_dir / f"page-{url_hash}.md"
        return target

    async def save_page(self, page: ExtractedPage) -> ArchivedMarkdownPage:
        """Convert a crawled webpage to Markdown and persist it atomically to disk."""
        markdown_text = page_to_markdown(page)
        content_hash = hashlib.sha256(markdown_text.encode("utf-8")).hexdigest()
        target = self._target_path_for(page.url, page.title)
        rel_path = str(target.relative_to(self._root))

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".md.tmp")
            tmp.write_text(markdown_text, encoding="utf-8")
            tmp.replace(target)

        await anyio.to_thread.run_sync(_write)
        return ArchivedMarkdownPage(
            url=page.url,
            domain=page.domain,
            title=page.title,
            markdown_path=target,
            relative_path=rel_path,
            markdown_text=markdown_text,
            content_hash=content_hash,
            word_count=page.word_count,
        )

    async def read_markdown(self, relative_or_abs_path: str) -> str | None:
        """Safely read an archived Markdown file from the local archive."""
        candidate = Path(relative_or_abs_path)
        if not candidate.is_absolute():
            candidate = self._root / candidate
        resolved = candidate.resolve()
        if resolved != self._root and self._root not in resolved.parents:
            return None
        if not resolved.exists() or not resolved.is_file():
            return None

        def _read() -> str:
            return resolved.read_text(encoding="utf-8", errors="replace")

        return await anyio.to_thread.run_sync(_read)

    async def write_markdown(self, relative_or_abs_path: str, markdown_text: str) -> str:
        """Atomically overwrite an existing Markdown file strictly inside `<knowledge_dir>`."""
        candidate = Path(relative_or_abs_path)
        if not candidate.is_absolute():
            candidate = self._root / candidate
        resolved = candidate.resolve()
        if self._root not in resolved.parents:
            raise PermissionError("Refusing to write outside local knowledge archive")

        def _write() -> None:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            tmp = resolved.with_suffix(".md.tmp")
            tmp.write_text(markdown_text, encoding="utf-8")
            tmp.replace(resolved)

        await anyio.to_thread.run_sync(_write)
        return str(resolved.relative_to(self._root))

    async def save_vault_note(
        self,
        title: str,
        markdown_text: str,
        *,
        folder: str = "notes",
    ) -> tuple[str, int]:
        """Save a user-authored Markdown note into `<knowledge_dir>/pages/<folder>/`."""
        folder_dir = _safe_domain_dir(folder or "notes")
        slug = _safe_slug(title or "note")
        nonce = hashlib.sha256(
            f"{folder_dir}:{title}:{datetime.datetime.now(datetime.UTC).isoformat()}".encode()
        ).hexdigest()[:8]
        target = (self._pages_dir / folder_dir / f"{slug}-{nonce}.md").resolve()
        if self._pages_dir.resolve() not in target.parents:
            target = self._pages_dir / "notes" / f"note-{nonce}.md"

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".md.tmp")
            tmp.write_text(markdown_text, encoding="utf-8")
            tmp.replace(target)

        await anyio.to_thread.run_sync(_write)
        rel_path = str(target.relative_to(self._root))
        word_count = len(markdown_text.split())
        return rel_path, word_count

    async def delete_markdown(self, relative_or_abs_path: str) -> bool:
        """Safely remove an archived Markdown file if it lives inside `<knowledge_dir>`."""
        candidate = Path(relative_or_abs_path)
        if not candidate.is_absolute():
            candidate = self._root / candidate
        resolved = candidate.resolve()
        if self._root not in resolved.parents:
            return False

        def _unlink() -> bool:
            if resolved.exists() and resolved.is_file():
                resolved.unlink()
                return True
            return False

        return await anyio.to_thread.run_sync(_unlink)

    async def update_index(self, entries: list[tuple[str, str, str, int]]) -> None:
        """Regenerate `<knowledge_dir>/INDEX.md` catalog of archived websites."""
        index_path = self._root / "INDEX.md"

        def _write_index() -> None:
            self._root.mkdir(parents=True, exist_ok=True)
            lines = [
                "# Local Offline Knowledge Archive",
                "",
                "Archived websites converted to clean Markdown for instant offline recall.",
                "",
                "| Title | Source URL | Local File | Words |",
                "| --- | --- | --- | ---: |",
            ]
            for title, url, rel_path, words in entries:
                safe_title = title.replace("|", "\\|").strip() or url
                lines.append(f"| {safe_title} | <{url}> | [{rel_path}]({rel_path}) | {words} |")
            lines.append("")
            tmp = index_path.with_suffix(".md.tmp")
            tmp.write_text("\n".join(lines), encoding="utf-8")
            tmp.replace(index_path)

        await anyio.to_thread.run_sync(_write_index)
