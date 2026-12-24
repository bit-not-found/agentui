"""Tests for Persistent Per-Conversation Todo List Manager & Multi-Query Adaptive Search."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from core.agent.events import RunEvent
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.crawler import WebCrawler
from core.rag.query_analyzer import (
    assess_search_sufficiency,
    build_adjusted_search_query,
    decompose_search_queries,
    get_datetime_context,
)
from core.rag.search import WebSearchClient
from core.tools.base import ToolContext


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for ch in self._chunks:
            yield (json.dumps(ch) + "\n").encode("utf-8")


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
        if ev_name and data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.asyncio
async def test_todo_persistence_per_conversation_api_and_incognito_cascade(
    tmp_path: Path,
) -> None:
    """Verify SQLite per-conversation todo isolation, CRUD API, and cascade on delete."""
    cfg = Settings(
        db_path=tmp_path / "todos.db",
        knowledge_dir=tmp_path / "knowledge",
        enable_verification_pass=False,
    )
    app = create_app(settings=cfg)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        c1 = (await client.post("/api/conversations", json={"title": "Chat 1"})).json()["id"]
        c2 = (await client.post("/api/conversations", json={"title": "Chat 2"})).json()["id"]
        c_inc = (await client.post("/api/conversations", json={"incognito": True})).json()["id"]

        # Add multiple items to Chat 1 and 1 item to Chat 2
        r_add = await client.post(
            f"/api/conversations/{c1}/todos",
            json={"items": ["Audit database schema", "Write migration", "Run pytest"]},
        )
        assert r_add.status_code == 201
        data1 = r_add.json()
        assert data1["total"] == 3
        assert [it["id"] for it in data1["items"]] == [1, 2, 3]
        assert data1["pending"] == 3

        await client.post(
            f"/api/conversations/{c2}/todos",
            json={"items": "Different chat task"},
        )
        await client.post(
            f"/api/conversations/{c_inc}/todos",
            json={"items": "Private ephemeral task"},
        )

        # Chat 2 stays completely isolated with its own numeric ID #1
        data2 = (await client.get(f"/api/conversations/{c2}/todos")).json()
        assert data2["total"] == 1
        assert data2["items"][0]["id"] == 1
        assert data2["items"][0]["text"] == "Different chat task"

        # Update item #1 -> done, item #2 -> in_progress
        r_upd1 = await client.patch(
            f"/api/conversations/{c1}/todos/1",
            json={"done": True, "notes": "Schema verified"},
        )
        assert r_upd1.status_code == 200
        assert r_upd1.json()["completed"] == 1

        r_upd2 = await client.patch(
            f"/api/conversations/{c1}/todos/2",
            json={"status": "in_progress"},
        )
        assert r_upd2.status_code == 200
        body2 = r_upd2.json()
        assert body2["in_progress"] == 1
        assert body2["items"][1]["emoji"] == "🔄"

        # Clear only completed items from Chat 1
        r_clr = await client.delete(f"/api/conversations/{c1}/todos?completed_only=true")
        assert r_clr.status_code == 200
        assert r_clr.json()["total"] == 2
        assert r_clr.json()["completed"] == 0

        # Deleting Incognito conversation cascades and removes its todos cleanly
        assert (await client.delete(f"/api/conversations/{c_inc}")).status_code == 204
        leftover = await app.state.repo.list_todos(c_inc)
        assert leftover == []


@pytest.mark.asyncio
async def test_todo_native_tools_add_list_update_clear(tmp_path: Path) -> None:
    """Verify native todo_add, todo_list, todo_update, todo_clear tools & live SSE emission."""
    cfg = Settings(db_path=tmp_path / "todo_tools.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(settings=cfg)

    async with app.router.lifespan_context(app):
        conv = await app.state.repo.create_conversation(title="Long Task")
        emitted: list[RunEvent] = []

        async def _emit(ev: RunEvent) -> None:
            emitted.append(ev)

        async def _ask(_kind: str, _payload: dict[str, Any]) -> Any:
            return True

        ctx = ToolContext(
            emit=_emit,
            ask=_ask,
            user={},
            conversation_id=conv.id,
            history=[],
        )

        reg = app.state.registry
        res_add = await reg.get("todo_add").run(
            {"items": ["Search critic reviews", "Search player complaints"]}, ctx
        )
        assert res_add.ok
        assert "#1" in res_add.content and "#2" in res_add.content
        assert any(ev.event == "todo.updated" and ev.data["total"] == 2 for ev in emitted)

        res_upd = await reg.get("todo_update").run(
            {"item_ids": 1, "status": "done", "notes": "99 Metascore initially"}, ctx
        )
        assert res_upd.ok
        assert "1/2 completed" in res_upd.content

        res_list = await reg.get("todo_list").run({}, ctx)
        assert res_list.ok
        assert "Search player complaints" in res_list.content

        res_missing = await reg.get("todo_update").run({"item_ids": 99, "status": "done"}, ctx)
        assert not res_missing.ok

        res_clr = await reg.get("todo_clear").run({"completed_only": True}, ctx)
        assert res_clr.ok
        assert "Cleared 1 completed" in res_clr.content


def test_decompose_search_queries_and_adaptive_offtopic_adjustment() -> None:
    """Multi-angle prompts split into focused queries; off-topic hits trigger query adjustment."""
    dt = get_datetime_context("UTC")

    # 1. Reception / all angles -> 3 distinct focused queries (NOT one sweeping search!)
    q_gta = decompose_search_queries("GTA 6 reception from all angles", dt=dt, max_queries=3)
    assert len(q_gta) == 3
    assert any("critic" in q.lower() for q in q_gta)
    assert any("backlash" in q.lower() or "complaints" in q.lower() for q in q_gta)
    assert any("sales" in q.lower() for q in q_gta)

    # 2. Comparative query -> 2 focused queries
    q_cmp = decompose_search_queries("RTX 5090 vs RX 9070 XT", dt=dt, max_queries=3)
    assert len(q_cmp) == 2

    # 3. Simple atomic query stays 1 clean query
    q_simple = decompose_search_queries("Springs weather tomorrow", dt=dt, max_queries=3)
    assert len(q_simple) == 1

    # 4. Off-topic passages MUST be flagged as low topical relevance (even across 3 domains!)
    @dataclass
    class _FakePassage:
        domain: str
        title: str
        heading: str
        content: str
        is_snippet: bool = False

    offtopic = [
        _FakePassage(
            "a.com",
            "Weather Forecast",
            "",
            "Sunny skies and mild winds expected across the coast all week. " * 10,
        ),
        _FakePassage(
            "b.com",
            "Cooking Recipes",
            "",
            "Best pasta sauce recipes with fresh basil and olive oil. " * 10,
        ),
        _FakePassage(
            "c.com",
            "Travel Guide",
            "",
            "Top beaches and hiking trails for summer vacations. " * 10,
        ),
    ]
    needs_retry, reason = assess_search_sufficiency(
        offtopic, query="Nasty C Jiggy Jigga lyrics Strings and Bling"
    )
    assert needs_retry is True
    assert "low topical relevance" in reason

    # 5. Adaptive query adjuster generates distinct non-repeating reformulations across attempts
    q1 = build_adjusted_search_query(
        "Nasty C Jiggy Jigga lyrics",
        dt=dt,
        prior_queries=["Nasty C Jiggy Jigga lyrics"],
        attempt=1,
        missing_terms=["jiggy", "jigga", "lyrics"],
    )
    q2 = build_adjusted_search_query(
        "Nasty C Jiggy Jigga lyrics",
        dt=dt,
        prior_queries=["Nasty C Jiggy Jigga lyrics", q1],
        attempt=2,
        missing_terms=["lyrics"],
    )
    assert q1.lower() != "nasty c jiggy jigga lyrics"
    assert q2.lower() not in {"nasty c jiggy jigga lyrics", q1.lower()}


@pytest.mark.asyncio
async def test_web_search_adjusts_query_when_round1_is_offtopic(tmp_path: Path) -> None:
    """When Round 1 returns off-topic hits, web_search adjusts its query & finds real content."""
    seen_queries: list[str] = []

    class _OffTopicThenRelevantTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                q = parse_qs(urlparse(url).query).get("q", [""])[0]
                seen_queries.append(q)
                if len(seen_queries) == 1:
                    # Round 1 returns 2 unrelated pages (wrong topic!)
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://offtopic1.example.com/news",
                                    "title": "Generic Tech Roundup",
                                    "content": "Unrelated smartphone news and hardware updates.",
                                },
                                {
                                    "url": "https://offtopic2.example.com/blog",
                                    "title": "General Lifestyle Blog",
                                    "content": "Coffee brewing tips and morning routines.",
                                },
                            ]
                        },
                    )
                # Adjusted Round 2 returns the actual relevant pages!
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://relevant1.example.com/rust-async",
                                "title": "Tokio Rust Async Cancellation Guide",
                                "content": (
                                    "Tokio cancel safety in Rust async requires careful "
                                    "select! handling and drop guards."
                                ),
                            },
                            {
                                "url": "https://relevant2.example.com/tokio-docs",
                                "title": "Rust Async Cancel Safety Explained",
                                "content": (
                                    "Cancel safety guarantees an async future in Tokio can be "
                                    "dropped mid-poll without losing buffered data."
                                ),
                            },
                        ]
                    },
                )
            if "offtopic" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>Unrelated</title></head><body>"
                        "<article><p>Nothing about programming here at all, just daily "
                        "coffee tips and smartphone rumors for general readers.</p></article>"
                        "</body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "relevant1" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>Tokio Rust Async Cancellation Guide</title></head>"
                        "<body><article><p>In Tokio Rust async programming, cancel safety means "
                        "dropping a future inside tokio::select! never loses partial reads or "
                        "corrupts channel state.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "relevant2" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>Rust Async Cancel Safety Explained</title></head>"
                        "<body><article><p>Rust async cancel safety is critical with Tokio "
                        "streams and framed sockets when multiplexing tasks.</p></article>"
                        "</body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404)

    mock_http = httpx.AsyncClient(transport=_OffTopicThenRelevantTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)
    cfg = Settings(
        db_path=tmp_path / "adjust.db",
        knowledge_dir=tmp_path / "knowledge",
        enable_verification_pass=False,
    )
    app = create_app(settings=cfg, search_client=search_client, crawler=crawler)

    async with app.router.lifespan_context(app):
        conv = await app.state.repo.create_conversation(title="Adjust")
        statuses: list[str] = []

        async def _emit(ev: RunEvent) -> None:
            if ev.event == "tool.status":
                statuses.append(str(ev.data.get("description", "")))

        async def _ask(_k: str, _p: dict[str, Any]) -> Any:
            return True

        ctx = ToolContext(emit=_emit, ask=_ask, user={}, conversation_id=conv.id, history=[])
        res = await app.state.registry.get("web_search").run(
            {"query": "Tokio Rust async cancel safety", "deep": True}, ctx
        )
        assert res.ok
        # Must have adjusted the search query to a DIFFERENT query after off-topic Round 1!
        assert len(seen_queries) >= 2
        assert seen_queries[1].lower() != seen_queries[0].lower()
        assert any("Adjusting search" in s and "low topical relevance" in s for s in statuses)
        assert "cancel safety" in res.content.lower()

    await mock_http.aclose()


@pytest.mark.asyncio
async def test_multi_query_search_with_agent2_missed_areas_and_todo_tracking(
    tmp_path: Path,
) -> None:
    """E2E: /search splits into 3 Agent-1 queries + Agent-2 runs 2 missed-area queries + Todos."""
    seen_search_queries: list[str] = []

    class _MultiQueryCouncilOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:4b"}]})
            if path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "4B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                self.payloads.append(body)
                sys_text = body["messages"][0]["content"]
                user_text = body["messages"][-1]["content"]

                if "strict search query rewriter" in sys_text:
                    assert body["options"]["temperature"] == 0.0
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "queries": [
                                            "GTA 6 critic reviews metascore awards 2026",
                                            "GTA 6 user score player backlash complaints 2026",
                                            "GTA 6 sales figures launch performance 2026",
                                        ]
                                    }
                                ),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                if "Pass 1 (Initial Research Analyst" in sys_text:
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "- Critics praised GTA 6 with a 99 Metascore [1].\n"
                                    "- Launch sales reached $3.8bn day one [3]."
                                ),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                if "Pass 2 (Independent Fact-Checker" in sys_text:
                    # Pass 2 sees Agent 1's tracked todos AND runs 2 NEW queries for missed areas!
                    assert "Active Research Todo Checklist" in user_text
                    audit_json = json.dumps(
                        {
                            "fact_checks": [
                                "Verified launch revenue and high critic score [1][3]."
                            ],
                            "missing_angles": [
                                "Chapter 1 slow pacing complaints",
                                "Console 30fps performance debate",
                            ],
                            "verify_queries": [
                                "GTA 6 chapter 1 slow pacing complaints 2026",
                                "GTA 6 30fps performance PS5 debate 2026",
                            ],
                        }
                    )
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": audit_json},
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                # Pass 3 (Final Answer): sees completed Todo Checklist + Agent 1 + Agent 2 sources!
                assert "Research & Task Todo Checklist" in user_text
                assert "Verify (Agent 2):" in user_text
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": (
                                "GTA 6 earned rave critic scores [1] and $3.8bn day-one sales "
                                "[3], while players debated the 5.6 user score [2], Chapter 1's "
                                "slow pacing [4], and the 30fps console cap [5]."
                            ),
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))
            return httpx.Response(404)

    class _MultiAngleWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                q = parse_qs(urlparse(url).query).get("q", [""])[0]
                seen_search_queries.append(q)
                ql = q.lower()
                if "critic" in ql:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://ign.example.com/gta6-critics",
                                    "title": "GTA 6 Critic Reviews",
                                    "content": "GTA 6 critic reviews praise a 99 Metascore.",
                                },
                                {
                                    "url": "https://gamespot.example.com/gta6-critics",
                                    "title": "GameSpot GTA 6 Review",
                                    "content": "Essential open-world masterpiece in 2026.",
                                },
                            ]
                        },
                    )
                if "backlash" in ql or "user score" in ql:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://tribune.example.com/gta6-userscore",
                                    "title": "GTA 6 User Score Drops to 5.6",
                                    "content": "GTA 6 player backlash pulled user score to 5.6.",
                                },
                                {
                                    "url": "https://reddit.example.com/gta6-complaints",
                                    "title": "GTA 6 Player Complaints Thread",
                                    "content": "Players express mixed reactions to launch issues.",
                                },
                            ]
                        },
                    )
                if "sales" in ql:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://bbc.example.com/gta6-sales",
                                    "title": "GTA 6 Sales Hit $3.8bn Day One",
                                    "content": "GTA 6 hit $3.8bn in single-day retail sales.",
                                },
                                {
                                    "url": "https://cnbc.example.com/gta6-sales",
                                    "title": "Take-Two Launch Performance",
                                    "content": "Record launch sales figures across PS5 and Xbox.",
                                },
                            ]
                        },
                    )
                if "chapter 1" in ql or "pacing" in ql:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://watchmojo.example.com/gta6-pacing",
                                    "title": "GTA 6 Chapter 1 Pacing Complaints",
                                    "content": "Fans complained about Chapter 1 slow pacing.",
                                },
                                {
                                    "url": "https://kotaku.example.com/gta6-pacing",
                                    "title": "Why GTA 6 Opens Slowly",
                                    "content": "Slow pacing and early chores divided veterans.",
                                },
                            ]
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://df.example.com/gta6-30fps",
                                "title": "GTA 6 PS5 30fps Performance Analysis",
                                "content": "GTA 6 runs at a 30fps cap on PS5 consoles.",
                            },
                            {
                                "url": "https://eurogamer.example.com/gta6-30fps",
                                "title": "Console Framerate Debate",
                                "content": "Players debated the 30fps performance mode on PS5.",
                            },
                        ]
                    },
                )
            # Return clean full HTML for every crawled page
            slug = urlparse(url).path.strip("/").replace("-", " ")
            return httpx.Response(
                200,
                text=(
                    f"<html><head><title>{slug}</title></head><body><article>"
                    f"<p>Detailed 2026 report covering {slug}: GTA 6 critic reviews, "
                    "player backlash, sales figures, chapter 1 slow pacing, and 30fps "
                    "PS5 performance analysis verified across multiple outlets.</p>"
                    "</article></body></html>"
                ),
                headers={"content-type": "text/html"},
            )

    fake_ollama = _MultiQueryCouncilOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MultiAngleWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "multi_query.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=False,
        enable_verification_pass=True,
    )
    app = create_app(
        settings=cfg,
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "/search GTA 6 reception from all angles", "model": "qwen3.5:4b"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) Agent 1 ran 3 distinct focused queries + Agent 2 ran 2 independent missed-area queries!
        tool_queries = [
            d["arguments"]["query"]
            for n, d in events
            if n == "tool.call" and d["name"] == "web_search"
        ]
        assert len(tool_queries) == 5
        assert any("critic" in q.lower() for q in tool_queries)
        assert any("backlash" in q.lower() or "complaints" in q.lower() for q in tool_queries)
        assert any("sales" in q.lower() for q in tool_queries)
        assert any("chapter 1" in q.lower() for q in tool_queries)
        assert any("30fps" in q.lower() for q in tool_queries)

        # 2) Persistent Todo List tracked all 5 Agent 1 + Agent 2 research tasks and marked done!
        assert any(n == "todo.updated" for n, _ in events)
        todos_resp = (await client.get(f"/api/conversations/{cid}/todos")).json()
        assert todos_resp["total"] == 5
        assert todos_resp["completed"] == 5
        assert any(it["text"].startswith("Search:") for it in todos_resp["items"])
        assert any(it["text"].startswith("Verify (Agent 2):") for it in todos_resp["items"])

        # 3) Clean final Pass 3 answer incorporates ALL angles
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "$3.8bn" in visible
        assert "Chapter 1" in visible
        assert "30fps" in visible

    await mock_http.aclose()
    await ollama.aclose()


@pytest.mark.asyncio
async def test_hows_gta6_with_memory_always_searches_first_and_runs_full_harness(
    tmp_path: Path,
) -> None:
    """Reproduces 'Hows GTA 6' with pre-seeded memory: MUST search live web FIRST + fuse memory."""

    class _MemorySeducedOrchestratorThenCouncilOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:4b"}]})
            if path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "4B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                self.payloads.append(body)
                sys_text = body["messages"][0]["content"]
                user_text = body["messages"][-1]["content"]

                # Orchestrator reasons that live GTA 6 info is needed and dispatches its OWN
                # focused web_search queries (instead of relying on auto-executing web search)!
                if "fast tool & RAG orchestrator" in sys_text:
                    orch_plan = json.dumps(
                        {
                            "action": "tools",
                            "calls": [
                                {
                                    "tool": "web_search",
                                    "args": {"query": "GTA 6 critic reviews metascore 2026"},
                                },
                                {
                                    "tool": "web_search",
                                    "args": {"query": "GTA 6 player backlash complaints 2026"},
                                },
                                {
                                    "tool": "web_search",
                                    "args": {"query": "GTA 6 launch sales figures 2026"},
                                },
                            ],
                            "reason": "Need live 2026 GTA 6 reception and sales data.",
                        }
                    )
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": orch_plan,
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                if "strict search query rewriter" in sys_text:
                    assert body["options"]["temperature"] == 0.0
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "queries": [
                                            "GTA 6 critic reviews metascore awards 2026",
                                            "GTA 6 user score player backlash complaints 2026",
                                            "GTA 6 sales figures launch performance 2026",
                                        ]
                                    }
                                ),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                if "Pass 1 (Initial Research Analyst" in sys_text:
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "- GTA 6 launched Nov 19, 2026 on PS5 & Xbox Series [1].\n"
                                    "- Critics praised Vice City [1]; users debated 5.6 [2]."
                                ),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                if "Pass 2 (Independent Fact-Checker" in sys_text:
                    audit = json.dumps(
                        {
                            "fact_checks": ["Confirmed Nov 19, 2026 launch on PS5/Xbox Series."],
                            "missing_angles": ["Chapter 1 slow pacing"],
                            "verify_queries": ["GTA 6 chapter 1 pacing reviews 2026"],
                        }
                    )
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": audit},
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                # Pass 3 MUST receive BOTH fresh live web evidence AND Memorilla memory slots!
                assert "Memorilla Latent Memory" in sys_text
                assert "November 19, 2026" in user_text
                assert "Pass 2 Independent Fact-Check" in user_text
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": (
                                "GTA 6 launched November 19, 2026 on PS5 and Xbox Series in "
                                "Vice City/Leonida to rave critic reviews [1] and 60M estimated "
                                "sales, while players debated the 5.6 user score [2] and slow "
                                "Chapter 1 pacing [4]."
                            ),
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))
            return httpx.Response(404)

    class _GtaLiveWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                q = parse_qs(urlparse(url).query).get("q", [""])[0].lower()
                if "backlash" in q or "complaints" in q:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://tribune.example.com/gta6-user-score",
                                    "title": "GTA 6 User Score 5.6",
                                    "content": "GTA 6 Metacritic user score fell to 5.6 on PS5.",
                                },
                                {
                                    "url": "https://reddit.example.com/gta6-backlash",
                                    "title": "GTA 6 Player Reactions",
                                    "content": "Players discuss 30fps cap and bugs.",
                                },
                            ]
                        },
                    )
                if "chapter 1" in q or "pacing" in q:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://watchmojo.example.com/gta6-pacing",
                                    "title": "GTA 6 Chapter 1 Pacing",
                                    "content": "Chapter 1 slow pacing divided longtime GTA fans.",
                                },
                                {
                                    "url": "https://kotaku.example.com/gta6-pacing",
                                    "title": "GTA 6 Slow Start",
                                    "content": "Early chores in Leonida slowed Chapter 1 down.",
                                },
                            ]
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://ign.example.com/gta6-review",
                                "title": "GTA 6 Review (Nov 19, 2026)",
                                "content": (
                                    "GTA 6 launched November 19, 2026 on PS5 and Xbox Series "
                                    "in Vice City / Leonida."
                                ),
                            },
                            {
                                "url": "https://bbc.example.com/gta6-launch",
                                "title": "GTA 6 Sales Hit $3.8bn",
                                "content": "Grand Theft Auto VI broke single-day sales records.",
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>GTA 6 Launch Coverage</title></head><body><article>"
                    "<p>Grand Theft Auto VI launched November 19, 2026 on PS5 and Xbox Series "
                    "in Vice City, Leonida. Critics praised the open world while players "
                    "debated the 5.6 Metacritic user score and Chapter 1 pacing.</p>"
                    "</article></body></html>"
                ),
                headers={"content-type": "text/html"},
            )

    fake_ollama = _MemorySeducedOrchestratorThenCouncilOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_GtaLiveWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "hows_gta6.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=True,
        enable_verification_pass=True,
    )
    app = create_app(
        settings=cfg,
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Pre-seed strong Memorilla archive + past chat (the exact trigger that bypassed search!)
        await app.state.memory_store.upsert_document(
            kind="web_page",
            title="Third-Party Estimate Puts GTA 6 Near 60 Million Sales in Three Weeks",
            content=(
                "Alinea Analytics estimates GTA 6 reached nearly 60 million sales across PS5 "
                "and Xbox Series in its first three weeks after launch."
            ),
            source_ref="https://finance.yahoo.com/gta6-60m",
        )
        await app.state.memory_store.upsert_document(
            kind="episode",
            title="Hows the reception with GTA 6 from all angles",
            content="Past discussion of GTA 6 reception, critic scores, and launch sales.",
            source_ref="conv_prev",
        )

        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "Hows GTA 6", "model": "qwen3.5:4b"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) MUST have run live multi-query web_search FIRST (NEVER skipped via memory!)
        ws_queries = [
            d["arguments"]["query"]
            for n, d in events
            if n == "tool.call" and d["name"] == "web_search"
        ]
        assert len(ws_queries) >= 4  # 3 Agent-1 targeted queries + 1 Agent-2 verification query!

        # 2) Full 3-Pass Council + Todo tracking ran cleanly!
        assert any(n == "agent.stage" and d.get("stage") == "pass1" for n, d in events)
        assert any(n == "agent.stage" and d.get("stage") == "pass2" for n, d in events)
        assert any(n == "todo.updated" for n, _ in events)

        # 3) Final grounded answer uses verified live facts + memory (no PS6/2025 hallucinations!)
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "November 19, 2026" in visible
        assert "PS5" in visible
        assert "Chapter 1" in visible

    await mock_http.aclose()
    await ollama.aclose()
