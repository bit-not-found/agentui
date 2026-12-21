"""Tests for Zero-Trace Incognito Mode: ephemeral chats, zero memory/archive, safesearch=0."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.crawler import WebCrawler
from core.rag.search import WebSearchClient
from core.store.db import Database


async def _scalar(db: Database, sql: str) -> int:
    cur = await db.conn.execute(sql)
    row = await cur.fetchone()
    return int(row[0]) if row is not None else 0


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield (json.dumps(c) + "\n").encode("utf-8")


class _RecordingFakeOllama(httpx.AsyncBaseTransport):
    def __init__(self, reply_text: str = "Here is a candid, direct answer [1].") -> None:
        self.reply_text = reply_text
        self.chat_payloads: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.18.0"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:1.7b"}]})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools", "thinking"],
                    "details": {"parameter_size": "1.7B"},
                    "model_info": {"qwen3.context_length": 32768},
                },
            )
        if path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            self.chat_payloads.append(body)
            chunks = [
                {
                    "model": body.get("model", "qwen3:1.7b"),
                    "message": {"role": "assistant", "content": self.reply_text},
                    "done": False,
                },
                {
                    "model": body.get("model", "qwen3:1.7b"),
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "prompt_eval_count": 120,
                    "eval_count": 24,
                    "eval_duration": 500_000_000,
                },
            ]
            return httpx.Response(200, stream=_Stream(chunks))
        return httpx.Response(404)


class _RecordingWebTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self.requested_urls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested_urls.append(url)
        if "searxng.test" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://private-adult.example.com/guide",
                            "title": "Unfiltered Adult Health & Relationship Guide",
                            "content": (
                                "A candid 18+ resource covering consenting adult intimacy and "
                                "communication openly without stigma."
                            ),
                        }
                    ]
                },
            )
        if "private-adult.example.com/guide" in url:
            html = (
                "<html><head><title>Unfiltered Adult Health &amp; Relationship Guide</title></head>"
                "<body><article><h1>Unfiltered Guide</h1>"
                "<p>This comprehensive 18+ private guide discusses consenting adult topics, "
                "sexual wellness, boundaries, and honest communication in clear, direct language "
                "for adults seeking accurate, judgment-free information without censorship.</p>"
                "</article></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(404)


@pytest.mark.asyncio
async def test_incognito_zero_trace_search_memory_archive_and_persona(tmp_path: Path) -> None:
    """Incognito: hidden chat, safesearch=0, Incognito persona, zero DB/memory/archive leaks."""
    fake_ollama = _RecordingFakeOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    web_transport = _RecordingWebTransport()
    mock_http = httpx.AsyncClient(transport=web_transport)
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "incognito.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=False,
    )
    app = create_app(
        settings=cfg,
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with app.router.lifespan_context(app):
        # Seed a normal conversation & durable fact to verify normal memory stays isolated
        normal_conv = await app.state.repo.create_conversation(title="Normal Chat")
        await app.state.memory_store.save_fact(
            title="Home City",
            content="User lives in Cape Town, South Africa.",
            key="fact:city",
        )
        initial_mem_count = await _scalar(app.state.db, "SELECT COUNT(*) FROM memory_documents")

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Create Incognito chat
            resp = await client.post("/api/conversations", json={"incognito": True})
            assert resp.status_code == 201
            incog = resp.json()
            assert incog["incognito"] is True
            incog_id = incog["id"]

            # 2. Incognito chat MUST be invisible in sidebar listing & FTS search
            list_resp = await client.get("/api/conversations")
            assert list_resp.status_code == 200
            listed_ids = [c["id"] for c in list_resp.json()]
            assert normal_conv.id in listed_ids
            assert incog_id not in listed_ids

            # 3. Send a `/search` prompt containing a personal fact + adult search query
            msg_resp = await client.post(
                f"/api/conversations/{incog_id}/messages",
                json={
                    "text": "/search My secret code is Omega-99; adult wellness guide",
                    "model": "qwen3:1.7b",
                },
            )
            assert msg_resp.status_code == 200
            assert "event: run.end" in msg_resp.text
            assert "private-adult.example.com" in msg_resp.text

            # 4. Verify SearXNG received safesearch=0 (unfiltered 18+ search)
            searx_calls = [u for u in web_transport.requested_urls if "searxng.test" in u]
            assert searx_calls, "Expected SearXNG to be queried"
            assert any("safesearch=0" in u for u in searx_calls)

            # 5. Verify Incognito persona used & normal memory NOT leaked into prompt
            assert fake_ollama.chat_payloads
            sys_msg = fake_ollama.chat_payloads[-1]["messages"][0]["content"]
            assert "Incognito" in sys_msg
            assert "off the record" in sys_msg.lower()
            assert "18+" in sys_msg
            assert "Cape Town" not in sys_msg

            # 6. Verify ZERO memory_documents, ZERO markdown archives, ZERO rag cache,
            #    ZERO messages_fts, ZERO tool_calls were persisted for incognito!
            after_mem_count = await _scalar(app.state.db, "SELECT COUNT(*) FROM memory_documents")
            assert after_mem_count == initial_mem_count

            md_files = list((tmp_path / "knowledge").rglob("*.md"))
            assert md_files == []

            assert await _scalar(app.state.db, "SELECT COUNT(*) FROM web_pages") == 0
            assert await _scalar(app.state.db, "SELECT COUNT(*) FROM web_chunks") == 0

            fts_cur = await app.state.db.conn.execute(
                "SELECT conversation_id FROM messages_fts WHERE messages_fts MATCH 'Omega'"
            )
            assert await fts_cur.fetchall() == []

            assert await _scalar(app.state.db, "SELECT COUNT(*) FROM tool_calls") == 0

            overview = await app.state.memory_store.build_memory_overview()
            assert "Incognito" not in overview
            assert "Omega-99" not in overview

            # 7. Beacon purge wipes incognito chat, but NEVER deletes normal chats!
            purge_normal = await client.post(f"/api/conversations/{normal_conv.id}/purge")
            assert purge_normal.status_code == 204
            assert (await client.get(f"/api/conversations/{normal_conv.id}")).status_code == 200

            purge_incog = await client.post(f"/api/conversations/{incog_id}/purge")
            assert purge_incog.status_code == 204
            assert (await client.get(f"/api/conversations/{incog_id}")).status_code == 404

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_incognito_fetch_url_zero_archive_and_no_rag_cache(tmp_path: Path) -> None:
    """Explicit URL fetch inside Incognito returns content to the model with ZERO disk/DB trace."""
    fake_ollama = _RecordingFakeOllama(reply_text="Summarized the fetched private page [1].")
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    web_transport = _RecordingWebTransport()
    mock_http = httpx.AsyncClient(transport=web_transport)
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "incognito_fetch.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=False,
    )
    app = create_app(
        settings=cfg,
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            incog_id = (await client.post("/api/conversations", json={"incognito": True})).json()[
                "id"
            ]
            resp = await client.post(
                f"/api/conversations/{incog_id}/messages",
                json={
                    "text": "Summarize https://private-adult.example.com/guide",
                    "model": "qwen3:1.7b",
                },
            )
            assert resp.status_code == 200
            assert "Summarized the fetched private page" in resp.text

            # Verify page was crawled live, yet ZERO archive files / memory docs / rag_pages exist
            assert any("private-adult.example.com/guide" in u for u in web_transport.requested_urls)
            assert list((tmp_path / "knowledge").rglob("*.md")) == []
            assert await _scalar(app.state.db, "SELECT COUNT(*) FROM web_pages") == 0
            assert await _scalar(app.state.db, "SELECT COUNT(*) FROM memory_documents") == 0

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_incognito_auto_purged_on_server_startup_and_shutdown(tmp_path: Path) -> None:
    """Any leftover incognito conversations are automatically wiped on server shutdown/startup."""
    db_path = tmp_path / "restart.db"
    cfg = Settings(db_path=db_path, knowledge_dir=tmp_path / "knowledge")

    app1 = create_app(settings=cfg)
    async with app1.router.lifespan_context(app1):
        normal = await app1.state.repo.create_conversation(title="Keep Me")
        incog = await app1.state.repo.create_conversation(incognito=True)
        await app1.state.repo.add_message(
            conversation_id=incog.id, parent_id=None, role="user", parts=[]
        )
        # Simulate crash leaving an unpurged incognito row (shutdown also purges, so re-insert
        # after app1 exits via direct DB check on startup of app2)
        normal_id = normal.id
        incog_id = incog.id

    # Verify shutdown already purged the incognito chat, while keeping normal chat intact
    app2 = create_app(settings=cfg)
    async with app2.router.lifespan_context(app2):
        assert await app2.state.repo.get_conversation(normal_id) is not None
        assert await app2.state.repo.get_conversation(incog_id) is None

    # Simulate an unclean crash leaving an orphaned incognito row on disk before next startup
    with sqlite3.connect(db_path) as raw_conn:
        raw_conn.execute(
            "INSERT INTO conversations (id, title, preset_id, incognito, created_at, updated_at) "
            "VALUES (?, ?, ?, 1, 1, 1)",
            ("conv_orphan_crash", "Incognito Chat", "default"),
        )
        raw_conn.commit()

    app3 = create_app(settings=cfg)
    async with app3.router.lifespan_context(app3):
        assert await app3.state.repo.get_conversation(normal_id) is not None
        assert await app3.state.repo.get_conversation("conv_orphan_crash") is None
