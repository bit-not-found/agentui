"""Tests for `/research` Agent Skill, `deep_research` tool, and Research-Agent-free runs."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.agent.router import parse_slash_command, route_user_turn
from core.config import REPO_ROOT, Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.crawler import WebCrawler
from core.rag.search import WebSearchClient
from core.skills.parser import parse_skill_md, validate_skill_spec
from core.tools.base import Tool, ToolResult, ToolSource
from core.tools.research import plan_research_queries, summarize_source_passages


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield (json.dumps(c) + "\n").encode("utf-8")


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event: str | None = None
    for line in raw.splitlines():
        if line.startswith("event: "):
            cur_event = line.removeprefix("event: ").strip()
        elif line.startswith("data: ") and cur_event is not None:
            events.append((cur_event, json.loads(line.removeprefix("data: "))))
            cur_event = None
    return events


def _dummy_tool(name: str, source: ToolSource = ToolSource.NATIVE) -> Tool:
    async def _fn(args: dict[str, Any], ctx: Any) -> ToolResult:
        return ToolResult(ok=True, content="ok")

    return Tool(
        id=f"{source.value}:{name}",
        name=name,
        description=f"Dummy {name}",
        parameters={"type": "object", "properties": {}},
        source=source,
        handler=_fn,
        enabled=True,
        requires_approval=False,
    )


def test_research_skill_discovered_and_validates_cleanly() -> None:
    """`skills/research/SKILL.md` parses with `/research` slash command and zero warnings."""
    skill_dir = REPO_ROOT / "skills" / "research"
    spec = parse_skill_md(skill_dir)
    assert spec.name == "research"
    assert spec.slash_command == "/research"
    assert spec.category == "research"
    assert "deep_research" in spec.allowed_tools
    assert "web_search" in spec.allowed_tools
    assert "fetch_url" in spec.allowed_tools

    validation = validate_skill_spec(
        name=spec.name,
        description=spec.description,
        body=spec.body,
        slash_command=spec.slash_command,
        allowed_tools=spec.allowed_tools,
    )
    assert validation.valid, validation.errors
    assert validation.warnings == []


def test_plan_research_queries_and_source_summarizer() -> None:
    """Query planner builds multi-angle standalone queries; summarizer strips boilerplate."""
    queries = plan_research_queries(
        "compare the current SQLite WAL vs PostgreSQL concurrency",
        max_queries=3,
    )
    assert 2 <= len(queries) <= 3
    # No raw conversational prefix and injects current year for "current" comparison
    assert all(not q.lower().startswith("compare the ") for q in queries)
    assert any("202" in q for q in queries)

    custom_queries = plan_research_queries(
        "WebAssembly component model",
        angles=["WebAssembly WIT interface types", "WASI preview 2 adoption"],
        max_queries=3,
    )
    assert len(custom_queries) >= 2
    assert any("wit" in q.lower() for q in custom_queries)

    summary = summarize_source_passages(
        [
            "Log In or Create Account to continue reading.",
            (
                "SQLite WAL mode allows concurrent readers alongside a single writer with "
                "sub-millisecond local reads. Benchmark tests in 2026 measured 85,000 reads/sec "
                "on NVMe storage without network round-trips."
            ),
        ],
        title="SQLite WAL Benchmarks",
        query_terms=["sqlite", "wal", "reads"],
        max_chars=300,
    )
    assert "Log In or Create Account" not in summary
    assert "85,000 reads/sec" in summary


def test_router_routes_slash_research_and_keeps_normal_turns_lean() -> None:
    """`/research` routes to `deep_research`; normal turns do not attach `deep_research`."""
    tools = [
        _dummy_tool("web_search", ToolSource.NATIVE),
        _dummy_tool("fetch_url", ToolSource.NATIVE),
        _dummy_tool("memory_search", ToolSource.NATIVE),
        _dummy_tool("deep_research", ToolSource.SKILL),
    ]

    cmd, arg = parse_slash_command("/research SQLite WAL concurrency benchmarks")
    assert cmd == "research"
    assert arg == "SQLite WAL concurrency benchmarks"

    slash_route = route_user_turn(
        "/research SQLite WAL concurrency benchmarks",
        tools,
        enable_proactive_grounding=True,
    )
    assert slash_route.mode == "proactive_ground"
    assert slash_route.reason == "slash_research_command"
    assert slash_route.active_skill_name == "research"
    assert slash_route.proactive_calls[0].tool_name == "deep_research"
    assert slash_route.proactive_calls[0].arguments["topic"] == "SQLite WAL concurrency benchmarks"

    intent_route = route_user_turn(
        "Do extensive research on Rust async runtime tradeoffs",
        tools,
        enable_proactive_grounding=True,
    )
    assert intent_route.mode == "tool_loop"
    assert intent_route.reason == "deep_research_intent"
    assert intent_route.active_skill_name == "research"
    assert any(t.name == "deep_research" for t in intent_route.selected_tools)

    # Normal casual turn stays direct and normal factual turn stays lean without deep_research
    casual_route = route_user_turn("hi", tools)
    assert casual_route.mode == "direct"
    assert casual_route.active_skill_name is None

    normal_route = route_user_turn("What is the latest Python version?", tools)
    assert normal_route.mode == "tool_loop"
    assert normal_route.active_skill_name is None
    assert all(t.name != "deep_research" for t in normal_route.selected_tools)


@pytest.mark.asyncio
async def test_normal_run_has_no_research_agent_passes_or_stage1_drawer(
    tmp_path: Path,
) -> None:
    """Default Settings normal runs skip Pass 1/Pass 2 Research Agent and stream directly."""
    cfg = Settings(
        db_path=tmp_path / "normal_clean.db",
        knowledge_dir=tmp_path / "knowledge",
    )
    assert cfg.enable_verification_pass is False
    assert cfg.enable_fast_orchestrator is False

    class _NormalOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.chat_calls: list[dict[str, Any]] = []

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
                self.chat_calls.append(body)
                # Ensure no Pass 1 / Pass 2 Research Agent prompts are ever sent on normal runs!
                sys_text = body["messages"][0]["content"]
                assert "Pass 1 (Initial Research Analyst" not in sys_text
                assert "Pass 2 (Independent Fact-Checker" not in sys_text

                if len(self.chat_calls) == 1:
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "thinking": "Checking live release version via web_search.",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "web_search",
                                            "arguments": {"query": "Python latest stable release"},
                                        }
                                    }
                                ],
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

                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "The latest stable release is **Python 3.14.2** [1].",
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

    class _MockWeb(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "searxng.test":
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "Python Downloads",
                                "url": "https://www.python.org/downloads/",
                                "content": "The latest stable release is Python 3.14.2.",
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    "<html><body><main><h1>Python Downloads</h1>"
                    "<p>Python 3.14.2 is the latest stable maintenance release.</p>"
                    "</main></body></html>"
                ),
            )

    fake_ollama = _NormalOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MockWeb())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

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
            json={"text": "What is the latest Python release?", "model": "qwen3.5:4b"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # ZERO Stage 1 Research Agent / Pass 1 / Pass 2 drawers on normal runs!
        stage_events = [d for n, d in events if n == "agent.stage"]
        assert stage_events == []
        # Only 2 clean LLM calls (tool call -> direct grounded answer)
        assert len(fake_ollama.chat_calls) == 2

        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "Python 3.14.2" in visible
        cits = [d for n, d in events if n == "citation"]
        assert len(cits) == 1
        assert cits[0]["id"] == "1"

    await mock_http.aclose()
    await ollama.aclose()


@pytest.mark.asyncio
async def test_slash_research_gathers_multi_angle_sources_with_per_source_summaries(
    tmp_path: Path,
) -> None:
    """`/research <topic>` runs `deep_research`, emits canonical cards, and summarizes sources."""
    searched_queries: list[str] = []

    class _ResearchWeb(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "searxng.test":
                q = request.url.params.get("q", "")
                searched_queries.append(q)
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "title": "SQLite WAL Architecture Guide",
                                "url": "https://sqlite.example.org/wal-guide?utm_source=tracker&ref=1",
                                "content": (
                                    "SQLite WAL mode provides concurrent reads and fast writes."
                                ),
                            },
                            {
                                "title": "PostgreSQL Local Concurrency Benchmarks",
                                "url": "https://pgbench.example.net/concurrency?fbclid=abc",
                                "content": (
                                    "PostgreSQL handles high concurrent write workloads with MVCC."
                                ),
                            },
                            {
                                "title": "Paywall Gate",
                                "url": "https://paywall.example.com/article",
                                "content": "Log In or Create Account to view this page.",
                            },
                        ]
                    },
                )
            if request.url.host == "sqlite.example.org":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    text=(
                        "<html><head><title>SQLite WAL Architecture Guide</title></head>"
                        "<body><nav>Home Docs Pricing</nav><article>"
                        "<h1>SQLite WAL Architecture Guide</h1>"
                        "<p>Write-Ahead Logging (WAL) lets SQLite serve unlimited concurrent "
                        "readers while a single writer appends to a separate WAL file. In local "
                        "embedded agent benchmarks, WAL sustains 85,000 reads per second with "
                        "zero network overhead and simple single-file backups.</p>"
                        "</article><footer>Retrieved 2026-01-01</footer></body></html>"
                    ),
                )
            if request.url.host == "pgbench.example.net":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    text=(
                        "<html><head><title>PostgreSQL Local Concurrency Benchmarks</title></head>"
                        "<body><article>"
                        "<h1>PostgreSQL Local Concurrency Benchmarks</h1>"
                        "<p>PostgreSQL uses Multi-Version Concurrency Control (MVCC) to support "
                        "many simultaneous writers without database-wide write locks. Benchmarks "
                        "show PostgreSQL scaling past 12,000 concurrent write transactions per "
                        "second, trading off a dedicated background server process.</p>"
                        "</article></body></html>"
                    ),
                )
            return httpx.Response(403, text="Forbidden")

    class _ResearchOllama(httpx.AsyncBaseTransport):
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

                # Active research skill guidance + per-source summaries in <evidence>
                assert "[Active Skill: research]" in sys_text
                assert "<evidence>" in user_text
                assert "Retrieved Source Summaries" in user_text
                assert "SQLite WAL Architecture Guide" in user_text
                assert "PostgreSQL Local Concurrency Benchmarks" in user_text
                assert "[1] " in user_text
                assert "[2] " in user_text
                assert "utm_source=" not in user_text
                assert "Log In or Create Account" not in user_text

                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": (
                                "## Research Summary\n"
                                "SQLite WAL excels at fast local reads (85,000 reads/sec) with "
                                "single-file simplicity [1], whereas PostgreSQL MVCC scales to "
                                "12,000+ concurrent write TPS when multiple simultaneous writers "
                                "are needed [2].\n\n"
                                "## Retrieved Source Summaries\n"
                                "- **[1] SQLite WAL Architecture Guide** (*sqlite.example.org*): "
                                "Explains WAL concurrent-reader mechanics and reports 85,000 local "
                                "reads/sec with zero network overhead.\n"
                                "- **[2] PostgreSQL Local Concurrency Benchmarks** "
                                "(*pgbench.example.net*): Reports MVCC scaling past 12,000 "
                                "concurrent write TPS with a dedicated server process."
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

    fake_ollama = _ResearchOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_ResearchWeb())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)
    cfg = Settings(
        db_path=tmp_path / "research_cmd.db",
        knowledge_dir=tmp_path / "knowledge",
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
            json={
                "text": "/research SQLite WAL vs PostgreSQL concurrency for local agents",
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) Activated the `research` skill and ran `deep_research`
        assert any(n == "tool.status" and d.get("id") == "skill:research" for n, d in events)
        assert any(n == "tool.call" and d.get("name") == "deep_research" for n, d in events)
        assert len(searched_queries) >= 2

        # 2) Emitted canonical UI source cards with stripped query params (no paywall boilerplate)
        cits = [d for n, d in events if n == "citation"]
        assert [c["id"] for c in cits] == ["1", "2"]
        assert all("?" not in c["source"] for c in cits)
        assert all("paywall.example.com" not in c["source"] for c in cits)

        # 3) Single clean synthesis call (no old Pass 1/Pass 2 Research Agent stages!)
        assert len(fake_ollama.payloads) == 1
        assert not any(n == "agent.stage" for n, _ in events)

        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "Retrieved Source Summaries" in visible
        assert "85,000 reads/sec" in visible
        assert "12,000+ concurrent write TPS" in visible

    await mock_http.aclose()
    await ollama.aclose()
