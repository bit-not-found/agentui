"""Tests for Memorilla-inspired Latent Semantic Memory, Offline Markdown Archive, and History."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from core.agent.history import prepare_conversation_history
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.memory.encoder import (
    HashLatentEncoder,
    HybridLatentEncoder,
    cosine_similarity,
    pack_vector,
    unpack_vector,
)
from core.memory.store import MemoryStore
from core.rag.crawler import WebCrawler
from core.rag.extractor import ExtractedPage, ExtractedSection
from core.rag.search import WebSearchClient
from core.schemas import Message, TextPart
from core.store.db import Database
from core.store.repo import Repository


class _SimpleStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield (json.dumps(chunk) + "\n").encode("utf-8")


class _RecordingOllama(httpx.AsyncBaseTransport):
    def __init__(self, *, reply_text: str = "Got it, noted.") -> None:
        self.reply_text = reply_text
        self.payloads: list[dict[str, Any]] = []
        self.embed_calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [True, False], "default": True},
                    "details": {"parameter_size": "1.7B"},
                    "model_info": {"qwen3.context_length": 40960},
                },
            )
        if request.url.path == "/api/embed":
            self.embed_calls += 1
            body = json.loads(request.content.decode("utf-8"))
            inputs = body.get("input", [])
            vecs = [[1.0 if "arch" in t.lower() else 0.2, 0.5, 0.3, 0.1] for t in inputs]
            return httpx.Response(200, json={"embeddings": vecs})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            self.payloads.append(body)
            return httpx.Response(
                200,
                stream=_SimpleStream(
                    [
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": self.reply_text},
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "eval_count": 8,
                            "eval_duration": 1_000_000_000,
                        },
                    ]
                ),
            )
        return httpx.Response(404, json={"error": "not found"})


async def test_latent_encoder_similarity_and_ollama_embed_fallback() -> None:
    enc = HashLatentEncoder(dim=256)
    v_movies = enc.encode_one("Top 50 classic action movies every man should watch")
    v_films = enc.encode_one("Must-see classic action movie recommendations")
    v_weather = enc.encode_one("Tomorrow's thunderstorm rainfall forecast in Tokyo")

    packed = pack_vector(v_movies.values)
    assert len(packed) == 256 * 4
    unpacked = unpack_vector(packed)
    assert abs(cosine_similarity(v_movies.values, unpacked) - 1.0) < 1e-5
    assert cosine_similarity(v_movies.values, v_films.values) > cosine_similarity(
        v_movies.values, v_weather.values
    )

    # Pluggable Ollama /api/embed encoder
    transport = _RecordingOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    hybrid = HybridLatentEncoder(ollama=ollama, embedding_model="nomic-embed-text")
    vecs = await hybrid.encode(["Arch Linux local setup", "Weather report"])
    assert transport.embed_calls == 1
    assert vecs[0].encoder_id == "ollama:nomic-embed-text"
    assert vecs[0].dim == 4
    await ollama.aclose()


async def test_website_archived_to_markdown_and_accessible_offline(tmp_path: Path) -> None:
    """Visited sites are saved as clean Markdown and remain retrievable when offline."""
    online = {"flag": True}

    class _ToggleWeb(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if not online["flag"]:
                raise httpx.ConnectError("Network offline", request=request)
            url = str(request.url)
            if "searxng.test" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://docs.example.com/memorilla-guide",
                                "title": "Memorilla Latent Memory Guide",
                                "content": "Memorilla encodes chunks once into latent vectors.",
                            }
                        ]
                    },
                )
            if "docs.example.com/memorilla-guide" in url:
                html = (
                    "<html><head><title>Memorilla Latent Memory Guide</title></head>"
                    "<body><main>"
                    "<h1>Memorilla Latent Memory Guide</h1>"
                    "<h2>Encode Once</h2>"
                    "<p>Memorilla encodes each document chunk once into a persistent "
                    "semantic vector store so repeated queries avoid re-reading raw corpora.</p>"
                    "<h2>Query-Dependent Compression</h2>"
                    "<p>At query time, a compact fixed-size memory representation is synthesized "
                    "for the frozen LLM to answer accurately with minimal tokens.</p>"
                    "</main></body></html>"
                )
                return httpx.Response(200, text=html, headers={"content-type": "text/html"})
            return httpx.Response(404, text="not found")

    web_client = httpx.AsyncClient(transport=_ToggleWeb())
    ollama_transport = _RecordingOllama(
        reply_text="Memorilla encodes chunks once and synthesizes compact query-dependent memory."
    )
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=ollama_transport),
    )

    app = create_app(
        settings=Settings(db_path=tmp_path / "archive.db", proactive_grounding=True),
        ollama_client=ollama,
        search_client=WebSearchClient(
            searxng_url="http://searxng.test/search?format=json&q=<query>",
            http_client=web_client,
        ),
        crawler=WebCrawler(
            http_client=web_client, skip_ssrf_check=True, enable_browser_render=False
        ),
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        # 1) Online fetch archives the webpage into clean Markdown + latent memory
        r1 = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Read https://docs.example.com/memorilla-guide"},
        )
        assert r1.status_code == 200

        pages_resp = await client.get("/api/memory/pages")
        assert pages_resp.status_code == 200
        pages = pages_resp.json()
        assert len(pages) == 1
        page_doc = pages[0]
        assert page_doc["title"] == "Memorilla Latent Memory Guide"
        assert page_doc["markdown_path"].endswith(".md")

        # Verify physical Markdown file & INDEX.md exist on disk with YAML frontmatter
        md_file = tmp_path / "knowledge" / page_doc["markdown_path"]
        assert md_file.exists()
        index_file = tmp_path / "knowledge" / "INDEX.md"
        assert index_file.exists()
        assert "Memorilla Latent Memory Guide" in index_file.read_text(encoding="utf-8")

        md_resp = await client.get(f"/api/memory/pages/{page_doc['id']}/markdown")
        assert md_resp.status_code == 200
        assert "---" in md_resp.text
        assert "## Encode Once" in md_resp.text
        assert "persistent semantic vector store" in md_resp.text

        # 2) Go 100% OFFLINE: fetch_url & memory_search STILL retrieve the archived page!
        online["flag"] = False

        fetch_tool = app.state.registry.get("fetch_url")
        assert fetch_tool is not None

        async def _noop_emit(_ev: Any) -> None:
            return None

        async def _noop_ask(*_a: Any) -> bool:
            return True

        from core.tools.base import ToolContext

        ctx = ToolContext(
            emit=_noop_emit, ask=_noop_ask, user={}, conversation_id=conv_id, history=[]
        )
        offline_fetch = await fetch_tool.run(
            {"url": "https://docs.example.com/memorilla-guide"}, ctx
        )
        assert offline_fetch.ok is True
        assert "Offline Archived Markdown Copy" in offline_fetch.content
        assert "## Query-Dependent Compression" in offline_fetch.content

        # Search API also finds it offline via latent semantic memory
        search_resp = await client.get(
            "/api/memory/search", params={"q": "persistent vector store compression"}
        )
        assert search_resp.status_code == 200
        hits = search_resp.json()
        assert len(hits) >= 1
        assert hits[0]["kind"] == "web_page"
        assert hits[0]["markdown_path"] == page_doc["markdown_path"]

        # memory_search native tool also recalls it cleanly
        mem_tool = app.state.registry.get("memory_search")
        assert mem_tool is not None
        mem_res = await mem_tool.run({"query": "Memorilla query-dependent compression"}, ctx)
        assert mem_res.ok is True
        assert "Memorilla Latent Memory Guide" in mem_res.content
        assert page_doc["markdown_path"] in mem_res.content

    await web_client.aclose()
    await ollama.aclose()


async def test_cross_conversation_memory_recall_and_crud_api(tmp_path: Path) -> None:
    """Facts learned in Conversation 1 are recalled automatically in Conversation 2."""
    ollama_transport = _RecordingOllama(
        reply_text="Nice to meet you Alex! Arch Linux on a ThinkPad T480 is a solid setup."
    )
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=ollama_transport),
    )
    app = create_app(
        settings=Settings(db_path=tmp_path / "cross_mem.db", proactive_grounding=True),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Conversation 1: user shares durable personal/system facts
        conv1 = (await client.post("/api/conversations", json={})).json()["id"]
        r1 = await client.post(
            f"/api/conversations/{conv1}/messages",
            json={
                "text": (
                    "My name is Alex. I live in Johannesburg. "
                    "I'm running Arch Linux on a ThinkPad T480."
                )
            },
        )
        assert r1.status_code == 200

        # Confirm facts and episode were persisted in SQLite latent memory
        stats = (await client.get("/api/memory/stats")).json()
        assert stats["by_kind"].get("fact", 0) >= 2
        assert stats["by_kind"].get("episode", 0) == 1

        # Conversation 2 (brand new session!): ask about location/OS -> memory injected in prompt!
        conv2 = (await client.post("/api/conversations", json={})).json()["id"]
        r2 = await client.post(
            f"/api/conversations/{conv2}/messages",
            json={"text": "What laptop OS am I running and which city do I live in?"},
        )
        assert r2.status_code == 200

        second_payload = ollama_transport.payloads[-1]
        system_msg = second_payload["messages"][0]["content"]
        assert "Relevant Long-Term Memory" in system_msg
        assert "Johannesburg" in system_msg
        assert "Arch Linux" in system_msg

        # Manual POST + DELETE memory API
        created = await client.post(
            "/api/memory",
            json={
                "title": "Preferred Framework",
                "content": "Prefer FastAPI with SQLite WAL for local backends.",
                "kind": "fact",
            },
        )
        assert created.status_code == 201
        doc_id = created.json()["id"]

        listed = (await client.get("/api/memory", params={"kind": "fact"})).json()
        assert any(d["id"] == doc_id for d in listed)

        deleted = await client.delete(f"/api/memory/{doc_id}")
        assert deleted.status_code == 204

    await ollama.aclose()


async def test_rolling_conversation_history_compaction_persists_summary(tmp_path: Path) -> None:
    """Long threads keep recent messages verbatim and roll older turns into SQLite summary."""
    db = Database(tmp_path / "hist.db")
    await db.open()
    repo = Repository(db)
    store = MemoryStore(db, knowledge_dir=tmp_path / "knowledge")

    conv = await repo.create_conversation(title="Long Thread")
    messages: list[Message] = []
    parent_id: str | None = None
    for i in range(1, 8):
        u = await repo.add_message(
            conversation_id=conv.id,
            parent_id=parent_id,
            role="user",
            parts=[TextPart(text=f"Turn {i} question about Python topic-{i} optimization")],
        )
        a = await repo.add_message(
            conversation_id=conv.id,
            parent_id=u.id,
            role="assistant",
            parts=[TextPart(text=f"Turn {i} detailed recommendation for topic-{i} performance.")],
        )
        messages.extend([u, a])
        parent_id = a.id

    prepared = await prepare_conversation_history(
        conversation_id=conv.id,
        history=messages,
        memory_store=store,
        window_messages=4,
        max_chars=4000,
    )

    assert len(prepared.recent_messages) == 4
    assert prepared.compacted_count == 10
    assert "topic-1" in prepared.rolling_summary
    assert "topic-5" in prepared.rolling_summary
    # Persisted in SQLite `conversation_summaries`
    cached = await store.get_conversation_summary(conv.id)
    assert cached is not None
    assert cached[1] == 10
    assert cached[0] == prepared.rolling_summary

    await db.close()


async def test_local_markdown_reader_by_url_on_demand_cache_and_refresh(tmp_path: Path) -> None:
    """Reader API serves cached local Markdown (normalized URLs), archives on demand, refreshes."""
    version = {"n": 1, "online": True}

    class _VersionedWeb(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if not version["online"]:
                raise httpx.ConnectError("Offline", request=request)
            html = (
                "<html><head><title>Local Reader Article</title></head>"
                "<body><main>"
                "<h1>Local Reader Article</h1>"
                "<h2>Architecture</h2>"
                f"<p>Edition {version['n']}: clean local Markdown reader with full offline access."
                "</p>"
                "<h2>Performance</h2>"
                "<p>Instant millisecond reads straight from disk and SQLite.</p>"
                "</main></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    web_http = httpx.AsyncClient(transport=_VersionedWeb())
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=_RecordingOllama()),
    )
    app = create_app(
        settings=Settings(db_path=tmp_path / "reader_api.db"),
        ollama_client=ollama,
        crawler=WebCrawler(http_client=web_http, skip_ssrf_check=True, enable_browser_render=False),
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1) On-demand archive when first clicked
        r1 = await client.get(
            "/api/memory/pages/by-url",
            params={"url": "https://reader.example.com/guide", "fetch_if_missing": True},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["from_cache"] is False
        assert d1["title"] == "Local Reader Article"
        assert "Edition 1" in d1["body_markdown"]
        assert d1["outline"] == ["Architecture", "Performance"]
        assert d1["markdown"].startswith("---")

        # 2) Go OFFLINE and query normalized URL variant (trailing slash + fragment + www)
        version["online"] = False
        r2 = await client.get(
            "/api/memory/pages/by-url",
            params={"url": "https://www.reader.example.com/guide/#Architecture"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["from_cache"] is True
        assert d2["id"] == d1["id"]
        assert "Edition 1" in d2["body_markdown"]

        # 3) Direct detail by doc ID also works offline
        r_id = await client.get(f"/api/memory/pages/{d1['id']}")
        assert r_id.status_code == 200
        assert r_id.json()["title"] == "Local Reader Article"

        # 4) Back online: POST /api/memory/pages/refresh updates local Markdown copy
        version["online"] = True
        version["n"] = 2
        r_ref = await client.post(
            "/api/memory/pages/refresh",
            json={"url": "https://reader.example.com/guide"},
        )
        assert r_ref.status_code == 200
        d_ref = r_ref.json()
        assert d_ref["from_cache"] is False
        assert "Edition 2" in d_ref["body_markdown"]

    await web_http.aclose()
    await ollama.aclose()


async def test_meta_history_overview_injects_past_chats_facts_and_archive(tmp_path: Path) -> None:
    """Asking if history is turned on / what chats we've had injects SQLite chats, facts & pages."""
    ollama_transport = _RecordingOllama(
        reply_text="Yes, my chat history is enabled! We discussed Qwen models earlier."
    )
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=ollama_transport),
    )
    app = create_app(
        settings=Settings(db_path=tmp_path / "meta_hist.db", proactive_grounding=True),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1) Create an earlier conversation + durable fact + archived web page
        conv_old = (
            await client.post("/api/conversations", json={"title": "Whats the latest Qwen model"})
        ).json()["id"]
        await client.post(
            f"/api/conversations/{conv_old}/messages",
            json={"text": "I'm working on building a local AI assistant on Arch Linux."},
        )
        await app.state.memory_store.upsert_document(
            kind="web_page",
            title="Qwen 4 Official Release Notes",
            content="Qwen 4 introduces improved reasoning and fast local inference.",
            source_ref="https://qwenlm.github.io/qwen4",
            markdown_path="pages/qwenlm.github.io/qwen4.md",
            metadata={"domain": "qwenlm.github.io", "word_count": 420},
        )

        # 2) Open a brand-new conversation and ask the meta-history question (including typo!)
        conv_new = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_new}/messages",
            json={"text": "Hi. Is your histroy turned on Do you know what chats we've had?"},
        )
        assert resp.status_code == 200

        # Must route directly (no web_search!) with full SQLite memory/history overview in prompt
        last_payload = ollama_transport.payloads[-1]
        assert "tools" not in last_payload
        sys_prompt = last_payload["messages"][0]["content"]
        assert "Persistent Local Chat History & Latent Memory Status: ENABLED" in sys_prompt
        assert "Whats the latest Qwen model" in sys_prompt
        assert "Qwen 4 Official Release Notes" in sys_prompt
        assert "local AI assistant" in sys_prompt

    await ollama.aclose()


async def test_agent_fast_archive_access_via_memorilla_direct_reader_ask_and_slash(
    tmp_path: Path,
) -> None:
    """Agent accesses archived pages instantaneously via Memorilla (direct, Ask URL, /archive)."""
    network_calls = {"count": 0}

    class _OfflineWeb(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            network_calls["count"] += 1
            raise httpx.ConnectError("Offline — must use local Memorilla archive!", request=request)

    ollama_transport = _RecordingOllama(
        reply_text="The ThinkPad T480 supports Power Bridge dual batteries and up to 64GB RAM [1]."
    )
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=ollama_transport),
    )
    web_http = httpx.AsyncClient(transport=_OfflineWeb())
    app = create_app(
        settings=Settings(
            db_path=tmp_path / "fast_archive.db",
            proactive_grounding=True,
            enable_verification_pass=False,
        ),
        ollama_client=ollama,
        search_client=WebSearchClient(
            searxng_url="http://searxng.test/search?format=json&q=<query>",
            http_client=web_http,
        ),
        crawler=WebCrawler(http_client=web_http, skip_ssrf_check=True, enable_browser_render=False),
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Seed one archived webpage via archive_web_page (writes .md + float32 Memorilla vectors)
        page = ExtractedPage(
            url="https://specs.example.com/t480",
            title="ThinkPad T480 Specs & Upgrades",
            domain="specs.example.com",
            published_at=None,
            text=(
                "The Lenovo ThinkPad T480 features Intel 7th/8th gen CPUs (including i5-7300U), "
                "dual SO-DIMM slots supporting up to 64GB DDR4 RAM, and the Power Bridge "
                "hot-swappable dual battery system (24Wh internal + up to 72Wh external)."
            ),
            sections=[
                ExtractedSection(
                    heading="Memory & CPU",
                    text=(
                        "ThinkPad T480 supports up to 64GB DDR4-2400 RAM across two SO-DIMM slots "
                        "and runs Arch Linux cleanly on Intel Core i5-7300U."
                    ),
                ),
                ExtractedSection(
                    heading="Power Bridge Battery System",
                    text=(
                        "Power Bridge pairs a 24Wh internal battery with a hot-swappable "
                        "external 24Wh, 48Wh, or 72Wh battery pack for all-day runtime."
                    ),
                ),
            ],
            outline=["Memory & CPU", "Power Bridge Battery System"],
            word_count=75,
        )
        await app.state.memory_store.archive_web_page(page)

        # 1) Natural factual query -> Research Agent sees Memorilla archive slots & compact tools,
        #    answers directly with 0 unnecessary network calls (no auto-search!) + emits citation!
        conv1 = (await client.post("/api/conversations", json={})).json()["id"]
        r1 = await client.post(
            f"/api/conversations/{conv1}/messages",
            json={"text": "What are the specs of ThinkPad T480?"},
        )
        assert r1.status_code == 200
        assert network_calls["count"] == 0
        payload1 = ollama_transport.payloads[-1]
        assert payload1.get("tools")
        combined1 = payload1["messages"][0]["content"] + "\n" + payload1["messages"][-1]["content"]
        assert "ThinkPad T480 Specs & Upgrades" in combined1
        assert "64GB DDR4" in combined1
        assert "event: citation" in r1.text
        assert "https://specs.example.com/t480" in r1.text

        # 1b) Explicit `/search` when offline -> attempts live search and seamlessly falls back
        #     to local Memorilla archive + emits citation!
        conv1b = (await client.post("/api/conversations", json={})).json()["id"]
        r1b = await client.post(
            f"/api/conversations/{conv1b}/messages",
            json={"text": "/search ThinkPad T480 specs"},
        )
        assert r1b.status_code == 200
        assert network_calls["count"] >= 1
        assert "event: citation" in r1b.text
        assert "https://specs.example.com/t480" in r1b.text

        # Reset counter to verify explicit archive routes STILL use 0 network calls!
        network_calls["count"] = 0

        # 2) Reader "Ask" button prompt (`Based on the archived page "..." (<url>), ...`)
        #    -> fetch_url serves instantaneously from local Memorilla archive (0 network calls!)
        conv2 = (await client.post("/api/conversations", json={})).json()["id"]
        r2 = await client.post(
            f"/api/conversations/{conv2}/messages",
            json={
                "text": (
                    'Based on the archived page "ThinkPad T480 Specs & Upgrades" '
                    "(https://specs.example.com/t480), explain the Power Bridge battery system."
                )
            },
        )
        assert r2.status_code == 200
        assert network_calls["count"] == 0
        assert "Instant Local Memorilla Archive" in r2.text
        assert "Power Bridge" in ollama_transport.payloads[-1]["messages"][-1]["content"]

        # 3) Explicit `/archive <query>` slash command -> instant Memorilla archive recall
        #    + clean stripped title!
        conv3 = (await client.post("/api/conversations", json={})).json()["id"]
        r3 = await client.post(
            f"/api/conversations/{conv3}/messages",
            json={"text": "/archive ThinkPad T480 battery"},
        )
        assert r3.status_code == 200
        assert network_calls["count"] == 0
        assert "Power Bridge" in ollama_transport.payloads[-1]["messages"][-1]["content"]
        detail3 = (await client.get(f"/api/conversations/{conv3}")).json()
        assert detail3["title"] == "ThinkPad T480 battery"

    await web_http.aclose()
    await ollama.aclose()
