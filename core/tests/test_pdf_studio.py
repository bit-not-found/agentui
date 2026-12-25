"""Tests for PDF Book & Study Studio: rendering, reading position, bookmarks, notes, and export."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pytest
from reportlab.pdfgen import canvas

from core.config import Settings
from core.main import create_app


def _make_sample_pdf_bytes() -> bytes:
    """Generate a real 3-page PDF in memory with distinct text per page."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.setTitle("Local Systems Handbook")
    c.setAuthor("Ada Lovelace")

    c.drawString(72, 740, "Chapter 1: Write-Ahead Logging Foundations")
    c.drawString(72, 710, "SQLite WAL enables concurrent readers with low latency.")
    c.showPage()

    c.drawString(72, 740, "Chapter 2: Indexing and BM25 Ranking")
    c.drawString(
        72, 710, "Full-text search combines term frequency with inverse document frequency."
    )
    c.showPage()

    c.drawString(72, 740, "Chapter 3: Studying Books With Marginalia")
    c.drawString(72, 710, "Page-linked notebook entries keep quotes connected to their source.")
    c.showPage()

    c.save()
    return buf.getvalue()


@pytest.mark.asyncio
async def test_pdf_studio_full_lifecycle_state_bookmarks_notes_render_search_and_export(
    tmp_path: Path,
) -> None:
    """End-to-end test of PDF inspection, rendering, resume state, bookmarks, notes, and export."""
    cfg = Settings(
        db_path=tmp_path / "pdf_studio.db",
        files_dir=tmp_path / "files",
        knowledge_dir=tmp_path / "knowledge",
    )
    app = create_app(settings=cfg)
    pdf_bytes = _make_sample_pdf_bytes()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1. Upload 3-page PDF
        up = await client.post(
            "/api/files/upload",
            files={"file": ("handbook.pdf", pdf_bytes, "application/pdf")},
        )
        assert up.status_code == 201, up.text
        file_id = up.json()["id"]

        # 2. Inspect PDF info (metadata, 3 pages, initial state)
        info_resp = await client.get(f"/api/files/{file_id}/pdf/info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["total_pages"] == 3
        assert info["title"] == "Local Systems Handbook"
        assert info["author"] == "Ada Lovelace"
        assert info["state"]["last_page"] == 1
        assert info["state"]["theme"] == "scroll"
        assert info["bookmarks"] == []
        assert info["notes"] == []

        # Full PDF-to-Markdown page extraction + disk caching
        assert len(info["pages"]) == 3
        assert info["pages"][0]["page"] == 1
        assert "Write-Ahead Logging Foundations" in info["pages"][0]["markdown"]
        assert "BM25 Ranking" in info["pages"][1]["markdown"]
        assert "Marginalia" in info["pages"][2]["markdown"]
        assert info["pages"][0]["word_count"] >= 8
        assert info["pages"][0]["is_image_page"] is False
        extracted_cache = app.state.file_store.pdf_cache_dir / file_id / "extracted_pages_v1.json"
        assert extracted_cache.exists()

        # 3. Render page 1 PNG (when pdftoppm is installed) and verify caching
        if info["has_renderer"]:
            img1 = await client.get(f"/api/files/{file_id}/pdf/pages/1/render?dpi=96")
            assert img1.status_code == 200
            assert img1.headers["content-type"] == "image/png"
            assert img1.content.startswith(b"\x89PNG\r\n\x1a\n")
            cached_png = app.state.file_store.pdf_cache_dir / file_id / "p1_d96.png"
            assert cached_png.exists()

        # 4. Page text extraction & full-book search
        p2_text = await client.get(f"/api/files/{file_id}/pdf/pages/2/text")
        assert p2_text.status_code == 200
        assert "BM25 Ranking" in p2_text.json()["text"]
        assert p2_text.json()["total_pages"] == 3

        search = await client.get(
            f"/api/files/{file_id}/pdf/search",
            params={"q": "Marginalia"},
        )
        assert search.status_code == 200
        sdata = search.json()
        assert sdata["total_hits"] >= 1
        assert sdata["matches"][0]["page"] == 3
        assert "Marginalia" in sdata["matches"][0]["snippet"]

        # 5. Persist reading position & Book/Notebook theme preferences
        st_resp = await client.put(
            f"/api/files/{file_id}/pdf/state",
            json={
                "last_page": 2,
                "zoom": 1.15,
                "theme": "notebook",
                "paper_tone": "warm",
                "notebook_paper": "dot",
                "cover_solo": False,
                "reading_seconds_delta": 90,
            },
        )
        assert st_resp.status_code == 200
        st = st_resp.json()
        assert st["last_page"] == 2
        assert st["theme"] == "notebook"
        assert st["paper_tone"] == "warm"
        assert st["notebook_paper"] == "dot"
        assert st["cover_solo"] is False
        assert st["reading_seconds"] == 90

        # Also verify persisting any Markdown publication theme slug + sepia paper tone
        tpl_resp = await client.put(
            f"/api/files/{file_id}/pdf/state",
            json={
                "theme": "literary-book",
                "paper_tone": "sepia",
            },
        )
        assert tpl_resp.status_code == 200
        assert tpl_resp.json()["theme"] == "literary-book"
        assert tpl_resp.json()["paper_tone"] == "sepia"

        # Switch back to notebook theme for subsequent reopen checks
        back_resp = await client.put(
            f"/api/files/{file_id}/pdf/state",
            json={"theme": "notebook", "paper_tone": "warm"},
        )
        assert back_resp.status_code == 200

        # Strict extra="forbid" validation
        bad_st = await client.put(
            f"/api/files/{file_id}/pdf/state",
            json={"last_page": 2, "unknown_field": True},
        )
        assert bad_st.status_code == 422

        # Invalid theme slug rejected by pattern validation
        bad_theme = await client.put(
            f"/api/files/{file_id}/pdf/state",
            json={"theme": "../invalid theme!"},
        )
        assert bad_theme.status_code == 422

        # Files listing surfaces persisted last_page / total_pages progress badge
        files_list = (await client.get("/api/files")).json()
        pdf_row = next(item for item in files_list if item["id"] == file_id)
        assert pdf_row["last_page"] == 2
        assert pdf_row["total_pages"] == 3
        assert pdf_row["reading_theme"] == "notebook"

        # 6. Bookmarks CRUD
        bm1 = await client.post(
            f"/api/files/{file_id}/pdf/bookmarks",
            json={"page": 2, "label": "BM25 formula", "color": "violet"},
        )
        assert bm1.status_code == 201
        bm_id = bm1.json()["id"]
        assert bm1.json()["page"] == 2
        assert bm1.json()["color"] == "violet"

        # 7. Page-linked & general Notes CRUD (create, edit, pin)
        n1 = await client.post(
            f"/api/files/{file_id}/pdf/notes",
            json={
                "page": 2,
                "title": "BM25 intuition",
                "quote": (
                    "Full-text search combines term frequency with inverse document frequency."
                ),
                "content": "Great baseline for local RAG chunk scoring.",
                "color": "emerald",
                "kind": "highlight",
            },
        )
        assert n1.status_code == 201
        note_id = n1.json()["id"]

        n1_patch = await client.patch(
            f"/api/files/{file_id}/pdf/notes/{note_id}",
            json={"pinned": True, "content": "Updated note: also combine with domain diversity."},
        )
        assert n1_patch.status_code == 200
        assert n1_patch.json()["pinned"] is True
        assert "domain diversity" in n1_patch.json()["content"]

        # Full-page Markdown Notebook entry exports cleanly without internal marker heading
        nb_md = await client.post(
            f"/api/files/{file_id}/pdf/notes",
            json={
                "page": 3,
                "title": "__nb_markdown__",
                "content": "## Marginalia Insights\n- [x] Sync notebook to PDF pages",
                "color": "violet",
                "kind": "note",
            },
        )
        assert nb_md.status_code == 201

        # Re-open PDF info and verify everything resumed cleanly
        reopen = (await client.get(f"/api/files/{file_id}/pdf/info")).json()
        assert reopen["state"]["last_page"] == 2
        assert reopen["state"]["theme"] == "notebook"
        assert len(reopen["bookmarks"]) == 1
        assert len(reopen["notes"]) == 2
        assert reopen["notes"][0]["pinned"] is True

        # 8. Export study notes to Markdown & persist into Files library
        exp = await client.post(
            f"/api/files/{file_id}/pdf/export-notes",
            json={"save_to_files": True},
        )
        assert exp.status_code == 200
        exp_data = exp.json()
        assert "# Local Systems Handbook — Study Notes" in exp_data["markdown"]
        assert "BM25 formula" in exp_data["markdown"]
        assert "domain diversity" in exp_data["markdown"]
        assert "## Marginalia Insights" in exp_data["markdown"]
        assert "__nb_markdown__" not in exp_data["markdown"]
        assert exp_data["file"] is not None
        assert exp_data["file"]["filename"] == "handbook_study_notes.md"

        # 9. Delete bookmark, note, and finally PDF (verifying render cache cleanup!)
        assert (
            await client.delete(f"/api/files/{file_id}/pdf/bookmarks/{bm_id}")
        ).status_code == 200
        assert (await client.delete(f"/api/files/{file_id}/pdf/notes/{note_id}")).status_code == 200
        assert (await client.delete(f"/api/files/{file_id}")).status_code == 200
        assert not (app.state.file_store.pdf_cache_dir / file_id).exists()
