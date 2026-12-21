"""Tests for Web-RAG extraction, chunking, BM25 retrieval, SSRF guard, tools, and approvals."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.chunker import chunk_page
from core.rag.crawler import WebCrawler, validate_public_url
from core.rag.extractor import extract_html
from core.rag.retriever import WebRagStore, is_fresh_query
from core.rag.search import SearchHit, WebSearchClient
from core.store.db import Database


def test_extract_html_strips_boilerplate_and_keeps_structure() -> None:
    html = """
    <html>
      <head>
        <title>Johannesburg Weather Report</title>
        <meta property="article:published_time" content="2026-12-05T10:00:00Z">
        <script>console.log('noise');</script>
        <style>.x { color: red; }</style>
      </head>
      <body>
        <nav>Home | About | Contact</nav>
        <div class="cookie-banner">Accept all cookies to continue browsing</div>
        <main>
          <h1>Johannesburg Forecast</h1>
          <p>Today in Johannesburg, skies are sunny with a high of 26 degrees Celsius.</p>
          <h2>Hourly Table</h2>
          <table>
            <tr><th>Time</th><th>Temp</th></tr>
            <tr><td>12:00</td><td>24C</td></tr>
            <tr><td>15:00</td><td>26C</td></tr>
          </table>
        </main>
        <footer>Copyright 2026 Example Weather</footer>
      </body>
    </html>
    """
    page = extract_html("https://weather.example.com/jhb", html)
    assert page.title == "Johannesburg Weather Report"
    assert page.published_at == "2026-12-05T10:00:00Z"
    assert page.domain == "weather.example.com"
    assert "26 degrees Celsius" in page.text
    assert "15:00 | 26C" in page.text
    assert "console.log" not in page.text
    assert "Accept all cookies" not in page.text
    assert "Copyright 2026" not in page.text


def test_chunk_page_preserves_headings_and_size() -> None:
    html = (
        "<html><head><title>Guide</title></head><body><article>"
        "<h1>Setup</h1>"
        + "".join(
            f"<p>Paragraph {i}: Installing Python uv and FastAPI cleanly on Arch Linux.</p>"
            for i in range(12)
        )
        + "</article></body></html>"
    )
    page = extract_html("https://docs.example.com/guide", html)
    chunks = chunk_page(page, target_chars=300, overlap_chars=50)
    assert len(chunks) >= 2
    assert all(c.heading == "Setup" for c in chunks)
    assert all(c.title == "Guide" for c in chunks)


async def test_ssrf_guard_blocks_internal_urls() -> None:
    for blocked in (
        "http://127.0.0.1:11434/api/tags",
        "http://localhost:7777/api/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/admin",
        "http://192.168.1.1/",
        "file:///etc/passwd",
    ):
        ok, reason = await validate_public_url(blocked)
        assert ok is False, f"Expected {blocked} to be blocked"
        assert reason


async def test_web_rag_store_hybrid_bm25_diversity_and_budget(tmp_path: Path) -> None:
    db = Database(tmp_path / "rag.db")
    await db.open()
    store = WebRagStore(db)

    p1 = extract_html(
        "https://alpha.example.com/qwen",
        "<html><head><title>Qwen3 Release Notes</title></head><body><article>"
        "<h1>Qwen3 Architecture</h1>"
        "<p>Qwen3 1.7B supports native tool calling and thinking mode with 40960 context.</p>"
        "<p>On CPU-only laptops, Q4_K_M quantization runs at 6 to 10 tokens per second cleanly.</p>"
        "<p>Extra unrelated filler text about gardening and orchids repeated for testing.</p>"
        "</article></body></html>",
    )
    p2 = extract_html(
        "https://beta.example.com/benchmarks",
        "<html><head><title>Local LLM Benchmarks</title></head><body><article>"
        "<h1>ThinkPad T480 CPU Benchmarks</h1>"
        "<p>Qwen3 1.7B achieves 8 tokens per second on ThinkPad T480 CPU with num_ctx 4096.</p>"
        "</article></body></html>",
    )
    await store.index_page(p1, ttl_seconds=3600)
    await store.index_page(p2, ttl_seconds=3600)
    await store.index_search_snippets(
        [
            SearchHit(
                url="https://gamma.example.com/summary",
                title="Qwen3 Overview",
                snippet="Qwen3 supports tool calling and structured reasoning on local Ollama.",
            )
        ]
    )

    assert await store.has_fresh_page("https://alpha.example.com/qwen") is True
    assert is_fresh_query("latest Qwen3 release today") is True
    assert is_fresh_query("how does TCP three way handshake work") is False

    passages = await store.retrieve(
        "Qwen3 1.7B ThinkPad T480 tokens per second",
        top_k=4,
        max_per_domain=1,
        max_chars=2500,
        prefer_fresh=True,
    )
    assert len(passages) >= 2
    # Domain diversity: at most 1 chunk per domain
    domains = [p.domain for p in passages]
    assert len(domains) == len(set(domains))
    assert any("ThinkPad T480" in p.content for p in passages)

    await db.close()


class _SimpleNDJSONStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield (json.dumps(chunk) + "\n").encode("utf-8")


class _ToolLoopFakeOllama(httpx.AsyncBaseTransport):
    """Fake Ollama that emits a tool call on step 1 and synthesizes a grounded answer on step 2."""

    def __init__(self, tool_name: str, tool_args: dict[str, Any]) -> None:
        self.tool_name = tool_name
        self.tool_args = tool_args
        self.chat_calls: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [True], "default": True},
                    "model_info": {"qwen3.context_length": 40960},
                },
            )
        if path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            self.chat_calls.append(body)
            if len(self.chat_calls) == 1:
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_test_1",
                                    "function": {
                                        "name": self.tool_name,
                                        "arguments": self.tool_args,
                                    },
                                }
                            ],
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "eval_count": 10,
                        "eval_duration": 1_000_000_000,
                    },
                ]
                return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))

            # Step 2: confirm tool result reached the model and emit grounded final answer
            tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
            assert tool_msgs, "Expected role=tool message in second step"
            tool_text = tool_msgs[-1]["content"]
            answer = (
                "Grounded answer [1]: Johannesburg is 26°C and sunny."
                if "26 degrees" in tool_text
                else f"Handled tool result: {tool_text[:80]}"
            )
            chunks = [
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": answer},
                    "done": False,
                },
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "eval_count": 12,
                    "eval_duration": 1_500_000_000,
                },
            ]
            return httpx.Response(200, stream=_SimpleNDJSONStream(chunks))
        return httpx.Response(404, json={"error": "not found"})


class _MockWebTransport(httpx.AsyncBaseTransport):
    """Mocks SearXNG JSON search + public webpage HTML for deterministic Web-RAG tests."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "searxng.test" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://weather.example.com/jhb",
                            "title": "Johannesburg Weather Today",
                            "content": "Sunny 26 degrees Celsius in Johannesburg today.",
                            "publishedDate": "2026-12-05",
                        }
                    ]
                },
            )
        if "weather.example.com/jhb" in url:
            html = (
                "<html><head><title>Johannesburg Weather Today</title></head>"
                "<body><article><h1>Johannesburg</h1>"
                "<p>Current conditions in Johannesburg: 26 degrees Celsius, sunny skies.</p>"
                "</article></body></html>"
            )
            return httpx.Response(
                200,
                text=html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404, text="Not found")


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
        events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


async def test_end_to_end_web_search_rag_tool_loop(tmp_path: Path) -> None:
    fake_ollama = _ToolLoopFakeOllama("web_search", {"query": "Johannesburg weather today"})
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MockWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True)

    app = create_app(
        settings=Settings(db_path=tmp_path / "rag_loop.db", proactive_grounding=False),
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        # Verify GET /api/tools lists all 4 native tools.
        tools_resp = await client.get("/api/tools")
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["tools"]}
        assert {"web_search", "fetch_url", "current_time", "read_file"} <= tool_names

        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "What is the weather in Johannesburg today?"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        ev_names = [n for n, _ in events]

        assert "tool.call" in ev_names
        assert "tool.status" in ev_names
        assert "citation" in ev_names
        assert "tool.result" in ev_names
        assert "message.delta" in ev_names
        assert events[-1] == ("run.end", {"run_id": resp.headers["x-run-id"], "status": "done"})

        # Verify grounding system prompt and tools were sent to Ollama.
        assert fake_ollama.chat_calls[0]["tools"]
        assert "Today is " in fake_ollama.chat_calls[0]["messages"][0]["content"]

        # Verify persisted messages include tool_call (done), tool_result, and citation part!
        detail = (await client.get(f"/api/conversations/{conv_id}")).json()
        assert len(detail["messages"]) == 4  # user, assistant(tool_call), tool, assistant(final)
        tc_part = next(p for p in detail["messages"][1]["parts"] if p["type"] == "tool_call")
        assert tc_part["status"] == "done"
        cit_parts = [p for p in detail["messages"][3]["parts"] if p["type"] == "citation"]
        assert len(cit_parts) == 1
        assert cit_parts[0]["source"] == "https://weather.example.com/jhb"

        # Verify tool_calls audit row was persisted in SQLite.
        cursor = await app.state.db.conn.execute("SELECT name, ok, approved_by FROM tool_calls")
        rows = await cursor.fetchall()
        assert len(rows) == 1
        assert rows[0]["name"] == "web_search"
        assert rows[0]["ok"] == 1
        assert rows[0]["approved_by"] == "auto"

    await mock_http.aclose()
    await ollama.aclose()


async def test_read_file_approval_denied_and_approved(tmp_path: Path) -> None:
    notes_dir = tmp_path / "allowed"
    notes_dir.mkdir()
    sample_file = notes_dir / "note.txt"
    sample_file.write_text("Top secret local note content.", encoding="utf-8")

    # 1) Denied approval flow
    fake_ollama = _ToolLoopFakeOllama("read_file", {"path": str(sample_file)})
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    app = create_app(
        settings=Settings(db_path=tmp_path / "approve.db", allowed_file_dirs=[notes_dir]),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]

        async def _deny_pending() -> None:
            for _ in range(100):
                if app.state.approvals._pending:
                    approval_id = next(iter(app.state.approvals._pending.keys()))
                    r = await client.post(
                        f"/api/approvals/{approval_id}",
                        json={"decision": "deny"},
                    )
                    assert r.status_code == 200
                    assert r.json()["resolved"] is True
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("Pending approval never appeared")

        deny_task = asyncio.create_task(_deny_pending())
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Read note.txt"},
        )
        await deny_task

        events = _parse_sse(resp.text)
        assert any(n == "approval.request" and d["tool"] == "read_file" for n, d in events)
        tool_results = [d for n, d in events if n == "tool.result"]
        assert tool_results[0]["ok"] is False
        assert "denied" in tool_results[0]["content"].lower()

        # Verify PATCH /api/tools can disable approval or toggle tools.
        patch = await client.patch(
            "/api/tools/native:read_file",
            json={"requires_approval": False},
        )
        assert patch.status_code == 200
        assert patch.json()["requires_approval"] is False

        # Test direct read_file tool path traversal protection.
        rf_tool = app.state.registry.get("read_file")
        assert rf_tool is not None
        from core.tools.base import ToolContext

        async def _noop(*_a, **_kw):
            return None

        ctx = ToolContext(emit=_noop, ask=_noop, user={}, conversation_id=conv_id, history=[])
        denied_traversal = await rf_tool.run({"path": "/etc/passwd"}, ctx)
        assert denied_traversal.ok is False
        assert denied_traversal.error == "path_not_allowed"

        ok_read = await rf_tool.run({"path": "note.txt"}, ctx)
        assert ok_read.ok is True
        assert "Top secret local note content." in ok_read.content

    await ollama.aclose()


def test_extract_html_json_ld_dl_cards_and_links() -> None:
    html = """
    <html>
      <head>
        <title>Springs Weather Hub</title>
        <script type="application/ld+json">
          {
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "mainEntity": [{
              "@type": "Question",
              "name": "What is tomorrow's temperature in Springs?",
              "acceptedAnswer": {
                "@type": "Answer",
                "text": "Tomorrow in Springs expects a high of 27°C and afternoon storms."
              }
            }]
          }
        </script>
      </head>
      <body>
        <main>
          <dl>
            <dt>High</dt><dd>27°C</dd>
            <dt>Rain Chance</dt><dd>60%</dd>
          </dl>
          <a href="/en/za/springs/tomorrow">Tomorrow Weather Forecast</a>
          <a href="/premium_login.php">Premium Login</a>
        </main>
      </body>
    </html>
    """
    page = extract_html("https://openweather.example.com/en/za/springs", html)
    assert "High: 27°C" in page.text
    assert "Rain Chance: 60%" in page.text
    assert "high of 27°C and afternoon storms" in page.text
    link_urls = [lk.url for lk in page.links]
    assert "https://openweather.example.com/en/za/springs/tomorrow" in link_urls
    assert all("premium_login" not in u for u in link_urls)


class _DeepCrawlMockTransport(httpx.AsyncBaseTransport):
    """Mocks 403 blocked site + overview hub page + detailed subpage + off-topic mall."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "searxng.test" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://blocked.example.com/springs/weather",
                            "title": "Springs Weather Blocked",
                            "content": "Springs weather overview.",
                            "engines": ["google", "bing"],
                        },
                        {
                            "url": "https://blocked.example.com/premium_login.php",
                            "title": "Premium Login",
                            "content": "Sign in to view forecasts",
                        },
                        {
                            "url": "https://openweather.example.com/za/springs",
                            "title": "Springs Gauteng Weather Forecast Hub",
                            "content": "Weather overview for Springs Gauteng South Africa.",
                            "engines": ["google", "startpage"],
                        },
                        {
                            "url": "https://springsmall.example.com/shops",
                            "title": "Springs Mall Shopping Guide",
                            "content": "Springs Mall has 170 shops and free parking.",
                        },
                    ]
                },
            )
        if "blocked.example.com" in url:
            return httpx.Response(403, text="Access Denied")
        if url.rstrip("/") == "https://openweather.example.com/za/springs":
            html = (
                "<html><head><title>Springs Weather Hub</title></head><body><main>"
                "<h1>Springs Weather Overview</h1>"
                "<p>Select a forecast view for Springs, Gauteng, South Africa.</p>"
                '<a href="/za/springs/tomorrow-forecast">Tomorrow Weather Forecast Details</a>'
                "</main></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if url.rstrip("/") == "https://openweather.example.com/za/springs/tomorrow-forecast":
            html = (
                "<html><head><title>Tomorrow Forecast for Springs</title></head><body><main>"
                "<h1>Tomorrow in Springs, Gauteng</h1>"
                "<p>Tomorrow forecast for Springs: High 27°C, Low 15°C, 65% chance of "
                "afternoon thunderstorms with 18 km/h north-easterly wind.</p>"
                "</main></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        if "springsmall.example.com" in url:
            html = (
                "<html><head><title>Springs Mall</title></head><body><main>"
                "<p>Springs Mall has 170 retail stores, cinema, and free WiFi.</p>"
                "</main></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(404, text="Not found")


async def test_deep_web_search_backfills_403_clicks_subpage_and_filters_noise(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "deep_rag.db")
    await db.open()
    rag = WebRagStore(db)
    mock_http = httpx.AsyncClient(transport=_DeepCrawlMockTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(
        http_client=mock_http,
        skip_ssrf_check=True,
        enable_browser_render=False,
    )

    from core.tools.base import ToolContext
    from core.tools.native import register_native_tools
    from core.tools.registry import ToolRegistry

    registry = ToolRegistry()
    register_native_tools(
        registry,
        settings=Settings(db_path=tmp_path / "deep_rag.db", web_crawl_max_urls=2),
        rag_store=rag,
        search_client=search_client,
        crawler=crawler,
    )

    async def _noop(*_a, **_kw):
        return None

    ctx = ToolContext(emit=_noop, ask=_noop, user={}, conversation_id="c1", history=[])
    ws_tool = registry.get("web_search")
    assert ws_tool is not None
    res = await ws_tool.run(
        {"query": "Springs Gauteng weather forecast tomorrow", "deep": True},
        ctx,
    )
    assert res.ok is True
    # Proves depth-1 click-through opened /za/springs/tomorrow-forecast!
    assert "High 27°C, Low 15°C" in res.content
    assert "afternoon thunderstorms" in res.content
    # Proves 403 failure was transparently reported to the model!
    assert "HTTP 403" in res.content
    # Proves login page and single-term off-topic mall noise were filtered out!
    assert "premium_login" not in res.content
    assert "Springs Mall" not in res.content

    # Also verify fetch_url returns an actionable diagnostic on HTTP 403
    fu_tool = registry.get("fetch_url")
    assert fu_tool is not None
    fu_403 = await fu_tool.run({"url": "https://blocked.example.com/springs/weather"}, ctx)
    assert fu_403.ok is False
    assert "HTTP 403" in fu_403.content
    assert "Do NOT retry" in fu_403.content

    await mock_http.aclose()
    await db.close()


async def test_fetch_url_returns_full_untruncated_page_and_preserves_list_wrappers(
    tmp_path: Path,
) -> None:
    """Ensure fetch_url never truncates visited pages and never strips content divs like aomads."""
    items_html = "\n".join(
        f'<div class="aomads-group"><h3>Movie Title {i}</h3>'
        f"<p>Detailed review paragraph for Movie Title {i} covering plot, cast, and themes.</p>"
        "</div>"
        for i in range(1, 56)
    )
    big_html = (
        "<html><head><title>55 Must-See Movies</title></head>"
        f"<body><article><h1>55 Must-See Movies</h1>{items_html}</article></body></html>"
    )

    class _BigListTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=big_html, headers={"content-type": "text/html"})

    db = Database(tmp_path / "full_fetch.db")
    await db.open()
    rag = WebRagStore(db)
    http = httpx.AsyncClient(transport=_BigListTransport())
    crawler = WebCrawler(http_client=http, skip_ssrf_check=True, enable_browser_render=False)

    from core.tools.base import ToolContext
    from core.tools.native import register_native_tools
    from core.tools.registry import ToolRegistry

    registry = ToolRegistry()
    register_native_tools(
        registry,
        settings=Settings(db_path=tmp_path / "full_fetch.db"),
        rag_store=rag,
        crawler=crawler,
    )

    async def _noop(*_a, **_kw):
        return None

    ctx = ToolContext(emit=_noop, ask=_noop, user={}, conversation_id="c1", history=[])
    fu = registry.get("fetch_url")
    assert fu is not None
    res = await fu.run(
        {"url": "https://movies.example.com/55-must-see", "question": "Give me all 55 movies"},
        ctx,
    )
    assert res.ok is True
    assert "Complete Section Outline (55 items)" in res.content
    assert "1. Movie Title 1" in res.content
    assert "55. Movie Title 55" in res.content
    assert "Detailed review paragraph for Movie Title 55" in res.content
    assert "[truncated" not in res.content

    # Also verify WebRagStore returns the Complete List / Outline on list-style queries
    passages = await rag.retrieve("top 50 must see movies", top_k=4, max_chars=5000)
    assert any("Complete List / Outline" in p.heading for p in passages)
    assert any("55. Movie Title 55" in p.content for p in passages)

    await http.aclose()
    await db.close()


def test_extract_br_lyrics_div_deprioritizes_media_shells_and_rejects_stub_archives() -> None:
    """`<br>`-separated lyric divs extract cleanly, media players rank low, stubs don't archive."""
    from core.rag.search import SearchHit, _rank_search_hits
    from core.tools.native import _is_archivable_page

    # 1) Real-world lyrics HTML: nav <li> stubs + <br>-separated verses inside a div with nested div
    lyrics_html = """
    <html><head><title>Jiggy Jigga Lyrics - Example</title></head><body>
      <ul><li>top 50 lyrics</li><li>top 50 artists</li></ul>
      <div class="lyric">
        I ain't no celebrity, they don't know me they know the music<br>
        I was never a good student, look at what I do with the booth<br>
        Came straight out of Durban with the Strings and Bling sound<br>
        Every single verse hits harder when the beat drops down<br>
        <div class="tiny-badge">Verified</div>
        Hands up in the air when the chorus comes back around<br>
      </div>
    </body></html>
    """
    page = extract_html("https://lyrics.example.com/nasty-c/jiggy-jigga", lyrics_html)
    assert "they know the music" in page.text
    assert "Strings and Bling" in page.text
    assert page.word_count >= 35
    assert _is_archivable_page(page) is True

    # 2) Thin YouTube / copyright stub MUST NOT be archived into Memorilla!
    yt_stub = extract_html(
        "https://www.youtube.com/watch?v=abc123",
        (
            "<html><head><title>Song [Lyrics]</title></head>"
            "<body><p>© 2026 Google LLC</p></body></html>"
        ),
    )
    assert _is_archivable_page(yt_stub) is False

    # 3) Search ranking puts readable text/lyrics pages ABOVE YouTube / Spotify / Apple Music
    hits = [
        SearchHit(
            url="https://www.youtube.com/watch?v=123",
            title="Nasty C - Jiggy Jigga Lyrics",
            snippet="Nasty C Jiggy Jigga lyrics video",
        ),
        SearchHit(
            url="https://open.spotify.com/track/4aHWZO",
            title="Jiggy Jigga - Nasty C - Spotify",
            snippet="Listen to Jiggy Jigga on Spotify",
        ),
        SearchHit(
            url="https://music.apple.com/song/jiggy-jigga/1402615130",
            title="Jiggy Jigga - Song with Lyrics by Nasty C - Apple Music",
            snippet="Strings and Bling",
        ),
        SearchHit(
            url="https://www.lyricsify.com/lyrics/nasty-c/jiggy-jigga",
            title="Nasty C - Jiggy Jigga Lyrics",
            snippet="I ain't no celebrity they don't know me they know the music",
        ),
    ]
    ranked = _rank_search_hits(hits, "Nasty C Jiggy Jigga lyrics")
    assert ranked[0].url == "https://www.lyricsify.com/lyrics/nasty-c/jiggy-jigga"
