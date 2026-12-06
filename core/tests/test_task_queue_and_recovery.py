"""Tests for RunTaskQueue, CPU prefill heartbeats, context compaction, and stall recovery."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from core.agent.loop import RunManager
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.crawler import WebCrawler
from core.rag.search import WebSearchClient
from core.schemas import Message, TextPart, ToolResultPart


class _DelayedStream(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        initial_delay: float = 0.0,
    ) -> None:
        self._chunks = chunks
        self._initial_delay = initial_delay
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._initial_delay > 0:
            await asyncio.sleep(self._initial_delay)
        for chunk in self._chunks:
            yield (json.dumps(chunk) + "\n").encode("utf-8")

    async def aclose(self) -> None:
        self.closed = True


class _StallingOllamaTransport(httpx.AsyncBaseTransport):
    """Simulates Ollama stalling after a tool call (and optionally during Loop 2 too)."""

    def __init__(self, *, stall_loop2_too: bool = False) -> None:
        self.stall_loop2_too = stall_loop2_too
        self.call_count = 0
        self.streams: list[_DelayedStream] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [True], "default": True},
                    "model_info": {"qwen3.context_length": 40960},
                },
            )
        if request.url.path == "/api/chat":
            self.call_count += 1
            body = json.loads(request.content.decode("utf-8"))

            # Call 1: emit web_search tool call cleanly
            if self.call_count == 1:
                stream = _DelayedStream(
                    [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": {"query": "Springs weather tomorrow"},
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
                            "eval_count": 8,
                            "eval_duration": 1_000_000_000,
                        },
                    ]
                )
                self.streams.append(stream)
                return httpx.Response(200, stream=stream)

            # Call 2 (Loop 1 step 2 with tools still attached): STALL during prefill!
            if self.call_count == 2:
                stream = _DelayedStream(
                    [
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": "Never arrives"},
                            "done": True,
                        }
                    ],
                    initial_delay=10.0,
                )
                self.streams.append(stream)
                return httpx.Response(200, stream=stream)

            # Call 3 (Loop 2 draft_answer with tools=None)
            assert "tools" not in body
            if self.stall_loop2_too:
                stream = _DelayedStream(
                    [
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": "Never arrives"},
                            "done": True,
                        }
                    ],
                    initial_delay=10.0,
                )
                self.streams.append(stream)
                return httpx.Response(200, stream=stream)

            stream = _DelayedStream(
                [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "Recovered in Loop 2: Springs tomorrow is 27°C [1].",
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
                ],
                initial_delay=0.35,  # Long enough to emit a heartbeat (0.2s) before token 1
            )
            self.streams.append(stream)
            return httpx.Response(200, stream=stream)

        return httpx.Response(404, json={"error": "not found"})


class _MockWeb(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "searxng.test" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://weather.example.com/springs",
                            "title": "Springs Forecast",
                            "content": "Tomorrow in Springs: 27°C high, 14°C low, sunny.",
                        }
                    ]
                },
            )
        if "weather.example.com/springs" in url:
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>Springs Forecast</title></head>"
                    "<body><main><p>Tomorrow in Springs: 27°C high, 14°C low, sunny skies.</p>"
                    "</main></body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404, text="not found")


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


def test_context_compaction_keeps_latest_tool_and_trims_older() -> None:
    history = [
        Message(
            id="m1",
            conversation_id="c1",
            role="user",
            parts=[TextPart(text="Compare two things")],
            created_at=1,
        ),
        Message(
            id="m2",
            conversation_id="c1",
            role="tool",
            parts=[ToolResultPart(call_id="t1", ok=True, content="A" * 3000)],
            created_at=2,
        ),
        Message(
            id="m3",
            conversation_id="c1",
            role="tool",
            parts=[ToolResultPart(call_id="t2", ok=True, content="B" * 3000)],
            created_at=3,
        ),
    ]
    compacted = RunManager._compact_history_for_loop(
        history,
        latest_tool_max_chars=2000,
        older_tool_max_chars=300,
    )
    old_part = compacted[1].parts[0]
    new_part = compacted[2].parts[0]
    assert isinstance(old_part, ToolResultPart)
    assert isinstance(new_part, ToolResultPart)
    assert len(old_part.content) < 400
    assert "compacted" in old_part.content
    assert len(new_part.content) > 1900


async def test_loop1_stall_recovers_via_loop2_with_heartbeats_and_task_api(
    tmp_path: Path,
) -> None:
    transport = _StallingOllamaTransport(stall_loop2_too=False)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    mock_http = httpx.AsyncClient(transport=_MockWeb())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "stall_recover.db",
            proactive_grounding=False,
            llm_first_token_timeout_seconds=1.0,
            llm_chunk_timeout_seconds=1.0,
            llm_heartbeat_interval_seconds=0.2,
        ),
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "What is the weather in Springs tomorrow?"},
        )
        assert resp.status_code == 200
        run_id = resp.headers["x-run-id"]
        events = _parse_sse(resp.text)

        # Stuck stream from Call 2 was closed by watchdog, and Loop 2 delivered the full answer!
        assert transport.streams[1].closed is True
        deltas = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "Recovered in Loop 2: Springs tomorrow is 27°C [1]." in deltas
        assert any(
            n == "tool.status" and "Drafting answer on CPU" in d["description"] for n, d in events
        )
        assert events[-1] == ("run.end", {"run_id": run_id, "status": "done"})

        # Verify GET /api/runs/{run_id}/tasks reports the full task queue history
        tasks_resp = await client.get(f"/api/runs/{run_id}/tasks")
        assert tasks_resp.status_code == 200
        tasks = tasks_resp.json()["tasks"]
        kinds = [t["kind"] for t in tasks]
        assert kinds == ["research_step", "tool_execution", "research_step", "draft_answer"]
        assert tasks[2]["status"] == "timed_out"
        assert tasks[3]["status"] == "done"

    await mock_http.aclose()
    await ollama.aclose()


async def test_loop2_stall_delivers_deterministic_rescue_answer(tmp_path: Path) -> None:
    transport = _StallingOllamaTransport(stall_loop2_too=True)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    mock_http = httpx.AsyncClient(transport=_MockWeb())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "rescue.db",
            proactive_grounding=False,
            llm_first_token_timeout_seconds=1.0,
            llm_chunk_timeout_seconds=1.0,
            llm_heartbeat_interval_seconds=0.3,
        ),
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "What is the weather in Springs tomorrow?"},
        )
        assert resp.status_code == 200
        run_id = resp.headers["x-run-id"]
        events = _parse_sse(resp.text)

        # Both stalled LLM calls closed cleanly, and rescue_fallback delivered verified research!
        assert transport.streams[1].closed is True
        assert transport.streams[2].closed is True
        deltas = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "verified research findings" in deltas
        assert "27°C" in deltas
        assert events[-1] == ("run.end", {"run_id": run_id, "status": "done"})

        tasks = (await client.get(f"/api/runs/{run_id}/tasks")).json()["tasks"]
        assert tasks[-1]["kind"] == "rescue_fallback"
        assert tasks[-1]["status"] == "done"

    await mock_http.aclose()
    await ollama.aclose()


async def test_smart_router_direct_chat_skips_tool_bloat_and_proactive_grounds_web(
    tmp_path: Path,
) -> None:
    """Verify casual chat skips tool schema bloat and web queries proactively ground."""
    captured_payloads: list[dict[str, Any]] = []

    class _RecordingOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "model_info": {"qwen35.context_length": 40960},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                captured_payloads.append(body)
                return httpx.Response(
                    200,
                    stream=_DelayedStream(
                        [
                            {
                                "model": body["model"],
                                "message": {"role": "assistant", "content": "Watch Drive (2011)."},
                                "done": False,
                            },
                            {
                                "model": body["model"],
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "eval_count": 6,
                                "eval_duration": 1_000_000_000,
                            },
                        ]
                    ),
                )
            return httpx.Response(404, json={"error": "not found"})

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=_RecordingOllama()),
    )
    mock_http = httpx.AsyncClient(transport=_MockWeb())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(db_path=tmp_path / "router.db", proactive_grounding=True),
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]

        # 1) Plain chat: MUST send tools=None (zero 900-token tool schema bloat!)
        r1 = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Movie for a 25 male to watch alone"},
        )
        assert r1.status_code == 200
        assert len(captured_payloads) == 1
        assert "tools" not in captured_payloads[0]

        # 2) Weather query: runs web_search proactively, then ONE LLM call (tools=None)!
        r2 = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "What is the weather tomorrow in Springs?"},
        )
        assert r2.status_code == 200
        events = _parse_sse(r2.text)
        assert any(n == "tool.call" and d["name"] == "web_search" for n, d in events)
        assert any(n == "citation" for n, _ in events)
        # Only 1 additional LLM call (no wasted tool-planning LLM pass!)
        assert len(captured_payloads) == 2
        assert "tools" not in captured_payloads[1]
        assert "27°C" in captured_payloads[1]["messages"][-1]["content"]

    await mock_http.aclose()
    await ollama.aclose()
