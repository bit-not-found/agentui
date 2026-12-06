"""Tests for 2-loop research + synthesis engine and Optimized Search (SearXNG + Vane)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.crawler import WebCrawler
from core.rag.query_analyzer import analyze_query, assess_snippet_consistency
from core.rag.retriever import WebRagStore
from core.rag.search import WebSearchClient
from core.rag.vane import VaneClient
from core.store.db import Database
from core.tools.base import ToolContext
from core.tools.native import register_native_tools
from core.tools.registry import ToolRegistry


def test_query_analyzer_recency_temporal_and_complexity() -> None:
    # Weather tomorrow: temporal + recency + target date enriched
    weather = analyze_query("weather tomorrow in Springs", timezone_name="Africa/Johannesburg")
    assert weather.is_temporal is True
    assert weather.needs_fresh is True
    assert weather.dt is not None
    assert weather.dt.tomorrow_day in weather.enriched_query
    assert weather.recommended_mode == "simple"

    # Post-2023 year + comparative: recency + complexity -> deep mode
    comp = analyze_query("compare FastAPI vs Litestar performance in 2026")
    assert comp.needs_fresh is True
    assert comp.fresh_confidence >= 0.9
    assert comp.recommended_mode == "deep"
    assert any(t.kind == "comparative" for t in comp.triggers)

    # Evergreen simple fact: no recency, simple mode
    evergreen = analyze_query("capital of France")
    assert evergreen.needs_fresh is False
    assert evergreen.is_temporal is False
    assert evergreen.recommended_mode == "simple"


def test_snippet_consistency_assessment() -> None:
    forced = assess_snippet_consistency(
        ["Long detailed snippet " * 10], "anything", force_fetch=True
    )
    assert forced.needs_full_fetch is True

    short = assess_snippet_consistency(["Too short"], "Python typing")
    assert short.needs_full_fetch is True

    contradict = assess_snippet_consistency(
        [
            "Yes, the feature is enabled by default in all recent builds across platforms.",
            "No, it is disabled by default unless explicitly enabled in your environment.",
        ],
        "feature enabled default builds",
    )
    assert contradict.needs_full_fetch is True

    consistent = assess_snippet_consistency(
        [
            "Python 3.12 introduced improved error messages, PEP 695 type parameter syntax, "
            "and faster comprehensions across standard library modules.",
            "Type parameter syntax in Python 3.12 simplifies generic classes and functions "
            "while preserving full runtime compatibility and static checking.",
        ],
        "Python type parameter syntax",
    )
    assert consistent.needs_full_fetch is False


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield (json.dumps(chunk) + "\n").encode("utf-8")


class _ExhaustingToolOllama(httpx.AsyncBaseTransport):
    """Simulates a model that keeps calling tools until max_steps, then drafts in Loop 2."""

    def __init__(self, *, repeat_duplicate: bool = False) -> None:
        self.repeat_duplicate = repeat_duplicate
        self.chat_payloads: list[dict[str, Any]] = []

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
            body = json.loads(request.content.decode("utf-8"))
            self.chat_payloads.append(body)

            # When tools are provided (Loop 1), keep calling web_search with thinking
            if body.get("tools"):
                step = len(self.chat_payloads)
                q = (
                    "Springs weather tomorrow"
                    if self.repeat_duplicate
                    else f"Springs weather tomorrow attempt {step}"
                )
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "thinking": f"Research thought step {step}: found 27C forecast.",
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"call_{step}",
                                    "function": {"name": "web_search", "arguments": {"query": q}},
                                }
                            ],
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "eval_count": 12,
                        "eval_duration": 1_000_000_000,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))

            # Loop 2 (tools=None): confirm dossier carries Loop 1 thinking AND tool results!
            dossier_msg = body["messages"][-1]["content"]
            assert "Research Thinking Notes" in dossier_msg
            assert "found 27C forecast" in dossier_msg
            assert "Gathered Tool Evidence" in dossier_msg
            assert "27°C" in dossier_msg

            chunks = [
                {
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": "**Springs Tomorrow:** High of 27°C with light wind [1].",
                    },
                    "done": False,
                },
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "eval_count": 15,
                    "eval_duration": 1_500_000_000,
                },
            ]
            return httpx.Response(200, stream=_Stream(chunks))
        return httpx.Response(404, json={"error": "not found"})


class _MockSearchAndPage(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "searxng.test" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://weather.example.com/springs-tomorrow",
                            "title": "Springs Tomorrow Forecast",
                            "content": "Tomorrow in Springs: High 27°C, low 14°C, light wind.",
                        }
                    ]
                },
            )
        if "weather.example.com/springs-tomorrow" in url:
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>Springs Tomorrow Forecast</title></head>"
                    "<body><main><p>Springs weather tomorrow: High 27°C, low 14°C, "
                    "partly cloudy with light north wind.</p></main></body></html>"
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


async def test_two_loop_drafts_final_reply_after_max_steps_exhausted(tmp_path: Path) -> None:
    fake_ollama = _ExhaustingToolOllama(repeat_duplicate=False)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MockSearchAndPage())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "two_loop.db",
            default_max_steps=2,
            proactive_grounding=False,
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
            json={"text": "What will the weather be tomorrow in Springs?"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 2 Loop-1 research calls (with tools) + 1 Loop-2 synthesis call (tools=None)
        assert len(fake_ollama.chat_payloads) == 3
        assert fake_ollama.chat_payloads[0].get("tools")
        assert fake_ollama.chat_payloads[1].get("tools")
        assert "tools" not in fake_ollama.chat_payloads[2]

        # Final formatted answer streamed and citations persisted on final message!
        deltas = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "High of 27°C" in deltas
        assert any(
            n == "tool.status" and d["id"] == "synthesis" and d["done"] is True for n, d in events
        )
        assert events[-1][1]["status"] == "done"

        detail = (await client.get(f"/api/conversations/{conv_id}")).json()
        final_msg = detail["messages"][-1]
        assert final_msg["role"] == "assistant"
        assert any(p["type"] == "text" and "27°C" in p["text"] for p in final_msg["parts"])
        assert any(p["type"] == "citation" for p in final_msg["parts"])

    await mock_http.aclose()
    await ollama.aclose()


async def test_two_loop_stops_duplicate_calls_and_synthesizes(tmp_path: Path) -> None:
    fake_ollama = _ExhaustingToolOllama(repeat_duplicate=True)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MockSearchAndPage())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "dup_loop.db",
            default_max_steps=6,
            proactive_grounding=False,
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
            json={"text": "What will the weather be tomorrow in Springs?"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # Loop 1 broke early on step 2 duplicate instead of wasting 6 steps -> Loop 2 ran on call #3
        assert len(fake_ollama.chat_payloads) == 3
        assert "tools" not in fake_ollama.chat_payloads[2]
        deltas = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "High of 27°C" in deltas

    await mock_http.aclose()
    await ollama.aclose()


async def test_optional_vane_deep_search_routing(tmp_path: Path) -> None:
    class _MockVaneTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/search"
            return httpx.Response(
                200,
                json={
                    "message": (
                        "FastAPI excels at Pydantic validation while Litestar adds built-in DI."
                    ),
                    "sources": [
                        {
                            "content": "Benchmark comparing FastAPI and Litestar in 2026.",
                            "metadata": {
                                "title": "FastAPI vs Litestar 2026",
                                "url": "https://bench.example.com/fastapi-vs-litestar",
                            },
                        }
                    ],
                },
            )

    db = Database(tmp_path / "vane.db")
    await db.open()
    rag = WebRagStore(db)
    vane_http = httpx.AsyncClient(transport=_MockVaneTransport())
    vane = VaneClient(
        base_url="http://127.0.0.1:3000",
        chat_provider_id="prov-1",
        chat_model_key="suns3t:latest",
        embedding_provider_id="prov-2",
        embedding_model_key="nomic-embed-text",
        http_client=vane_http,
    )
    registry = ToolRegistry()
    register_native_tools(
        registry,
        settings=Settings(db_path=tmp_path / "vane.db", enable_vane=True),
        rag_store=rag,
        vane_client=vane,
    )

    citations: list[dict[str, Any]] = []

    async def _emit(ev: Any) -> None:
        if ev.event == "citation":
            citations.append(ev.data)

    async def _ask(*_a: Any) -> bool:
        return True

    ctx = ToolContext(emit=_emit, ask=_ask, user={}, conversation_id="c1", history=[])
    ws = registry.get("web_search")
    assert ws is not None
    res = await ws.run({"query": "compare FastAPI vs Litestar in 2026", "mode": "auto"}, ctx)
    assert res.ok is True
    assert "Vane" in res.content
    assert "Litestar" in res.content
    assert len(citations) == 1
    assert citations[0]["source"] == "https://bench.example.com/fastapi-vs-litestar"

    await vane_http.aclose()
    await db.close()
