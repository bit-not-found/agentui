"""Tests for rich HTML-to-Markdown fidelity, Linked Mentions API, and Full-Page Markdown Reader."""

from __future__ import annotations

from pathlib import Path

import httpx

from core.config import Settings
from core.main import create_app
from core.rag.extractor import extract_html


def test_extract_html_preserves_rich_markdown_structures() -> None:
    html = """
    <html>
      <head>
        <title>Release Notes 1.15</title>
        <meta property="article:published_time" content="2026-11-02T10:00:00Z">
      </head>
      <body>
        <article>
          <h1>What's new in 1.15</h1>
          <p>This update brings <strong>faster Mermaid diagrams</strong> with
             <a href="/docs/pele">Pele</a> and <code>CLI commands</code> for notes.</p>
          <figure>
            <img src="/images/mermaid-preview.png" alt="Mermaid preview" width="800" height="450">
            <figcaption>Mermaid diagram rendering preview</figcaption>
          </figure>
          <img src="/icons/tiny-logo.png" alt="Logo" width="16" height="16">
          <img src="data:image/png;base64,AAAA" alt="Tracking pixel">
          <h2>Diagrams and charts</h2>
          <blockquote>Mermaid diagrams now match your active theme automatically.</blockquote>
          <pre><code class="language-python">def render():\n    return "ok"\n</code></pre>
          <table>
            <thead>
              <tr><th>Feature</th><th>Status</th></tr>
            </thead>
            <tbody>
              <tr><td>Mermaid 12</td><td>Stable</td></tr>
              <tr><td>Bases Filters</td><td>Beta</td></tr>
            </tbody>
          </table>
          <ul>
            <li>Diagrams appear <em>faster</em> using theme fonts.</li>
            <li>Responsive zoom and pan controls.</li>
          </ul>
        </article>
      </body>
    </html>
    """
    page = extract_html("https://notes.example.com/releases/1-15", html)
    assert page is not None
    assert page.title == "Release Notes 1.15"
    assert page.published_at == "2026-11-02T10:00:00Z"

    full = page.text
    # Inline formatting and resolved URL links preserved
    assert "**faster Mermaid diagrams**" in full
    assert "[Pele](https://notes.example.com/docs/pele)" in full
    assert "`CLI commands`" in full
    assert "*faster*" in full

    # Meaningful content figure kept; tiny icon & data URI skipped
    assert (
        "![Mermaid diagram rendering preview](https://notes.example.com/images/mermaid-preview.png)"
        in full
    )
    assert "tiny-logo.png" not in full
    assert "data:image/png" not in full

    # Blockquote, fenced code block, and GFM pipe table preserved
    assert "> Mermaid diagrams now match your active theme automatically." in full
    assert "```python\ndef render():" in full
    assert "| Feature | Status |" in full
    assert "| --- | --- |" in full
    assert "| Mermaid 12 | Stable |" in full


async def test_memory_page_detail_returns_reading_time_links_and_related_mentions(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        db_path=tmp_path / "reader.db",
        knowledge_dir=tmp_path / "knowledge",
        default_model="suns3t:latest",
    )
    app = create_app(settings=cfg)

    async with app.router.lifespan_context(app):
        store = app.state.memory_store

        page_a = extract_html(
            "https://docs.example.com/guide/diagrams",
            """
            <html><head><title>Diagrams Guide</title></head><body>
              <article>
                <h1>Diagrams Guide</h1>
                <p>Explore the <a href="https://docs.example.com/guide/pele">Pele Engine</a>
                and <a href="https://external.example.org/spec">External Spec</a>
                for rendering details.</p>
                <h2>Architecture</h2>
                <p>Mermaid diagrams use responsive vector layouts and dark themes.</p>
              </article>
            </body></html>
            """,
        )
        page_b = extract_html(
            "https://docs.example.com/guide/pele",
            """
            <html><head><title>Pele Engine Reference</title></head><body>
              <article>
                <h1>Pele Engine Reference</h1>
                <p>Pele powers fast Mermaid diagram rendering without executing arbitrary code.</p>
              </article>
            </body></html>
            """,
        )
        page_c = extract_html(
            "https://docs.example.com/changelog",
            """
            <html><head><title>Release Changelog</title></head><body>
              <article>
                <h1>Release Changelog</h1>
                <p>Monthly platform release notes and stability improvements across releases.</p>
              </article>
            </body></html>
            """,
        )
        assert page_a is not None and page_b is not None and page_c is not None

        doc_a, _ = await store.archive_web_page(page_a)
        doc_b, _ = await store.archive_web_page(page_b)
        doc_c, _ = await store.archive_web_page(page_c)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(f"/api/memory/pages/{doc_a.id}")
            assert resp.status_code == 200
            data = resp.json()

            assert data["reading_time_minutes"] >= 1
            outgoing_urls = {item["url"] for item in data["outgoing_links"]}
            assert "https://docs.example.com/guide/pele" in outgoing_urls
            assert "https://external.example.org/spec" in outgoing_urls

            related_by_id = {item["id"]: item for item in data["related_pages"]}
            assert doc_b.id in related_by_id
            assert related_by_id[doc_b.id]["relation"] == "linked"
            assert doc_c.id in related_by_id
            assert related_by_id[doc_c.id]["relation"] == "same_domain"

            by_url = await client.get(
                "/api/memory/pages/by-url",
                params={
                    "url": "https://docs.example.com/guide/diagrams",
                    "fetch_if_missing": "false",
                },
            )
            assert by_url.status_code == 200
            by_url_data = by_url.json()
            assert by_url_data["from_cache"] is True
            assert len(by_url_data["related_pages"]) >= 2


async def test_ui_serves_expandable_fullpage_markdown_reader_workspace(tmp_path: Path) -> None:
    cfg = Settings(db_path=tmp_path / "ui.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(settings=cfg)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/")
            assert resp.status_code == 200
            html = resp.text

            # Side-pane default + icon-first expand, transformer, and theme dark-mode controls
            assert 'id="readerPane"' in html
            assert 'id="readerExpandBtn"' in html
            assert 'id="readerSideTransformBtn"' in html
            assert 'id="readerSideThemeDarkBtn"' in html
            assert 'id="readerCollapseBtn"' in html

            # Obsidian-inspired 3-pane full-page workspace + Live Studio + Zen full-screen elements
            assert 'id="readerTabsStrip"' in html
            assert 'id="readerVaultSidebar"' in html
            assert 'id="readerVaultTree"' in html
            assert 'id="readerInspectorRail"' in html
            assert 'id="readerOutlineList"' in html
            assert 'id="readerRelatedList"' in html
            assert 'id="readerLinksList"' in html
            assert 'id="readerHeroCallout"' in html
            assert 'id="readerExportMenu"' in html
            assert 'id="readerTransformPopover"' in html
            assert 'id="readerStylePopover"' in html
            assert 'id="readerThemeDarkBtn"' in html
            assert 'id="readerWideBtn"' in html
            assert "zen-fullscreen" in html
            assert 'id="readerTextureToggle"' in html
            assert 'id="readerFontSizeSlider"' in html
            assert 'id="readerLineHeightSlider"' in html
            assert 'id="readerWidthSlider"' in html
            assert 'id="readerStudioBtn"' in html
            assert 'id="readerMarkdownEditor"' in html
            assert 'id="readerDropOverlay"' in html
            assert 'id="readerPrintBtn"' in html
            assert 'id="templateCreatorDialog"' in html
            assert "@media print" in html

            # Upgraded Markdown renderer features
            assert "md-callout" in html
            assert "md-figure" in html
            assert "md-task-list" in html
            assert "md-highlight" in html
            assert "md-ext-link" in html
            assert "md-sidenote" in html


async def test_markdown_templates_api_and_dropin_extensibility(tmp_path: Path) -> None:
    templates_dir = tmp_path / "templates" / "markdown"
    templates_dir.mkdir(parents=True)

    cfg = Settings(
        db_path=tmp_path / "tpl.db",
        knowledge_dir=tmp_path / "knowledge",
        templates_dir=templates_dir,
    )
    app = create_app(settings=cfg)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Built-in 6 templates are always available
            resp = await client.get("/api/templates")
            assert resp.status_code == 200
            payload = resp.json()
            ids = {t["id"] for t in payload["templates"]}
            assert {
                "obsidian-reader",
                "broadsheet",
                "penguin-classic",
                "editorial-magazine",
                "academic-paper",
                "brutalist-zine",
            }.issubset(ids)

            # 2. User creates a new custom template via API -> persisted as JSON
            create_resp = await client.post(
                "/api/templates",
                json={
                    "id": "nordic-monograph",
                    "name": "Nordic Monograph",
                    "tagline": "Minimalist gallery essay",
                    "paper_default": "light",
                    "layout": {
                        "header_style": "magazine_hero",
                        "columns": 1,
                        "drop_cap": True,
                        "ornamental_hr": "· · ·",
                    },
                    "custom_css": (
                        ".reader-article-shell[data-template='nordic-monograph'] h2 "
                        "{ letter-spacing: 0.05em; }"
                    ),
                },
            )
            assert create_resp.status_code == 201
            assert (templates_dir / "nordic-monograph.json").exists()

            # 3. Drop-in JSON file directly into templates/markdown/ reloads live
            (templates_dir / "retro-terminal.json").write_text(
                '{"name": "Retro Terminal", "tagline": "Phosphor CRT notes", '
                '"paper_default": "midnight"}',
                encoding="utf-8",
            )
            listed = await client.get("/api/templates")
            assert listed.status_code == 200
            listed_ids = {t["id"] for t in listed.json()["templates"]}
            assert "nordic-monograph" in listed_ids
            assert "retro-terminal" in listed_ids

            # 4. Built-in templates cannot be deleted; custom templates can
            bad_del = await client.delete("/api/templates/broadsheet")
            assert bad_del.status_code == 400
            ok_del = await client.delete("/api/templates/nordic-monograph")
            assert ok_del.status_code == 204
            assert not (templates_dir / "nordic-monograph.json").exists()
