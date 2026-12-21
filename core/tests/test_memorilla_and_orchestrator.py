"""Tests for MEMORILLA learned memory slots & the quick no-think all-tools orchestrator."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.agent.orchestrator import build_compact_tool_catalog, parse_orchestrator_plan
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.memory.encoder import HybridLatentEncoder
from core.memory.store import MemoryStore
from core.rag.crawler import WebCrawler
from core.rag.search import WebSearchClient
from core.store.db import Database
from core.tools.base import Tool, ToolResult, ToolSource


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield (json.dumps(c) + "\n").encode("utf-8")


@pytest.mark.asyncio
async def test_memorilla_four_pillars_collection_query_budget_and_encode_once(
    tmp_path: Path,
) -> None:
    """Verify all 4 MEMORILLA pillars: full collection, query slots, fixed budget, encode-once."""
    db = Database(tmp_path / "memorilla.db")
    await db.open()
    encoder = HybridLatentEncoder()
    store = MemoryStore(db, knowledge_dir=tmp_path / "knowledge", encoder=encoder)

    try:
        # 1. Insert deep/old needle documents FIRST (before 650+ filler chunks!)
        await store.save_fact(
            title="Primary Laptop Hardware",
            content="User runs Arch Linux on a ThinkPad T480 with 16GB RAM and CPU-only Ollama.",
            key="fact:laptop",
        )
        await store.upsert_document(
            kind="episode",
            title="Sourdough Fermentation Chat",
            content=(
                "User asked about cold-proofing sourdough hydration at 74% with 18 hours "
                "in a 4C fridge for crispy blistered crust."
            ),
            source_ref="conv_old:msg_1",
            conversation_id="conv_old",
        )
        await store.upsert_document(
            kind="web_page",
            title="James Webb Exoplanet Atmosphere Guide",
            content=(
                "JWST NIRSpec detected carbon dioxide and methane signatures in the "
                "atmosphere of exoplanet K2-18b in 2026 observations."
            ),
            source_ref="https://space.example.com/jwst-k2-18b",
            markdown_path="pages/jwst.md",
        )

        # Push > 650 chunks into the collection (exceeding the old 600-chunk ceiling!)
        bulk_chunks = [
            (f"Section {i}", f"General filler catalog entry number {i} about mundane logistics.")
            for i in range(640)
        ]
        await store.upsert_document(
            kind="note",
            title="Large Reference Archive",
            chunks=bulk_chunks,
            source_ref="note:bulk-640",
        )

        enc_calls_after_bulk = encoder.encode_calls
        texts_after_bulk = encoder.texts_encoded

        # PILLAR 4: Reusable embeddings (re-upserting identical doc MUST NOT re-encode!)
        await store.upsert_document(
            kind="note",
            title="Large Reference Archive",
            chunks=bulk_chunks,
            source_ref="note:bulk-640",
        )
        assert encoder.encode_calls == enc_calls_after_bulk
        assert encoder.texts_encoded == texts_after_bulk

        # Adding 1 new doc encodes ONLY that 1 doc (never re-encodes past 640+ chunks!)
        await store.upsert_document(
            kind="note",
            title="Rust Async Tip",
            content="Use tokio::select carefully with cancellation safety.",
            source_ref="note:rust-tip",
        )
        assert encoder.encode_calls == enc_calls_after_bulk + 1
        assert encoder.texts_encoded == texts_after_bulk + 1

        # PILLAR 1 (Collection-wide) + PILLAR 2 (Query-dependent) + PILLAR 3 (Fixed token budget)
        readout_space = await store.read_memory_slots(
            "What did JWST detect on exoplanet K2-18b and what laptop am I running?",
            max_tokens=180,
            slot_count=5,
        )
        assert readout_space.collection_chunks_scanned >= 644
        assert readout_space.collection_docs_scanned >= 5
        assert readout_space.estimated_tokens <= 180
        assert "K2-18b" in readout_space.formatted_block
        assert "ThinkPad T480" in readout_space.formatted_block

        readout_bread = await store.read_memory_slots(
            "What sourdough hydration percentage and fridge proofing time did we discuss?",
            max_tokens=180,
            slot_count=5,
        )
        assert readout_bread.collection_chunks_scanned >= 644
        assert readout_bread.estimated_tokens <= 180
        assert "74%" in readout_bread.formatted_block
        assert "K2-18b" not in readout_bread.formatted_block

        # Online slot weight learning persists into SQLite across restarts!
        updated = await store.learn_from_readout(
            readout_space,
            assistant_text="On your ThinkPad T480, JWST detected CO2 and methane on K2-18b [1].",
        )
        assert updated >= 1

        # Reload a fresh MemoryStore instance over the same SQLite DB and verify persisted weights
        store2 = MemoryStore(db, knowledge_dir=tmp_path / "knowledge")
        stats = await store2.stats()
        assert any(s["activation_count"] >= 1 for s in stats["memorilla_slots"])
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_memorilla_slots_rest_api_and_stats(tmp_path: Path) -> None:
    """GET /api/memory/slots returns collection-wide fixed-budget readout and stats."""
    cfg = Settings(db_path=tmp_path / "slots_api.db", knowledge_dir=tmp_path / "knowledge")
    app = create_app(settings=cfg)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c,
    ):
        r_create = await c.post(
            "/api/memory",
            json={
                "kind": "fact",
                "title": "Preferred Editor",
                "content": "User prefers Neovim with LazyVim on Omarchy Linux.",
            },
        )
        assert r_create.status_code == 201

        r_slots = await c.get(
            "/api/memory/slots", params={"q": "What editor do I use?", "max_tokens": 160}
        )
        assert r_slots.status_code == 200
        body = r_slots.json()
        assert body["estimated_tokens"] <= 160
        assert body["collection_docs_scanned"] >= 1
        assert any("Neovim" in s["content"] for s in body["slots"])

        r_stats = await c.get("/api/memory/stats")
        assert r_stats.status_code == 200
        st = r_stats.json()
        assert len(st["memorilla_slots"]) == 5
        assert st["collection_chunks_in_ram"] >= 1


class _OrchestratorFakeOllama(httpx.AsyncBaseTransport):
    """Mocks both the fast no-think orchestrator pass and the Loop 2 final synthesis pass."""

    def __init__(self, orchestrator_reply: str) -> None:
        self.orchestrator_reply = orchestrator_reply
        self.chat_payloads: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [True, False], "default": True},
                    "details": {"parameter_size": "1.72B"},
                    "model_info": {"qwen3.context_length": 40960},
                },
            )
        if path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            self.chat_payloads.append(body)
            sys_msg = body["messages"][0]["content"] if body.get("messages") else ""

            # Pass 1: Abstracted Short-Thinking Planning Layer
            if "abstracted planning layer" in sys_msg:
                assert body.get("think") is True, (
                    "Orchestrator MUST keep think=True when model supports thinking!"
                )
                assert body.get("tools") is None, (
                    "Orchestrator uses compact catalog, not raw schemas"
                )
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "thinking": "Combine ThinkPad memory with 2026 Qwen3.5 CPU benchmark.",
                            "content": self.orchestrator_reply,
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

            # Pass 2: Final Synthesizer (or direct answer)
            chunks = [
                {
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": (
                            "On your ThinkPad T480, Qwen3.5 4B achieves 12 tok/s on CPU [1]."
                        ),
                    },
                    "done": False,
                },
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "eval_count": 18,
                    "eval_duration": 1_000_000_000,
                },
            ]
            return httpx.Response(200, stream=_Stream(chunks))
        return httpx.Response(404)


class _MockWebBenchmarkTransport(httpx.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "searxng.test" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "url": "https://bench.example.com/qwen35-cpu",
                            "title": "Qwen3.5 CPU Benchmarks 2026",
                            "content": "Qwen3.5 4B Q4_K_M reaches 12 tok/s on Intel ThinkPad CPU.",
                        }
                    ]
                },
            )
        if "bench.example.com/qwen35-cpu" in url:
            html = (
                "<html><head><title>Qwen3.5 CPU Benchmarks 2026</title></head>"
                "<body><article><h1>Qwen3.5 CPU Benchmarks</h1>"
                "<p>In 2026 testing, Qwen3.5 4B Q4_K_M reaches 12 tok/s on laptop CPUs with "
                "fast prompt prefill and clean tool calling across local RAG benchmarks.</p>"
                "</article></body></html>"
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(404)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").strip())
        if data_lines:
            out.append((ev, json.loads("\n".join(data_lines))))
    return out


@pytest.mark.asyncio
async def test_quick_no_think_orchestrator_all_tools_parallel_rag_and_memorilla_fusion(
    tmp_path: Path,
) -> None:
    """Fast no-think orchestrator sees ALL tools, runs parallel RAG, and fuses MEMORILLA + web."""
    plan_json = json.dumps(
        {
            "action": "tools",
            "calls": [
                {"tool": "memory_search", "args": {"query": "ThinkPad T480"}},
                {
                    "tool": "web_search",
                    "args": {"query": "Qwen3.5 CPU benchmark 2026", "deep": True},
                },
            ],
            "reason": "combine user hardware memory with live deep web benchmark",
        }
    )
    fake_ollama = _OrchestratorFakeOllama(plan_json)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MockWebBenchmarkTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "orch.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=True,
        enable_verification_pass=False,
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
        # Seed a durable fact in MEMORILLA before asking the question
        await client.post(
            "/api/memory",
            json={
                "kind": "fact",
                "title": "Laptop Setup",
                "content": "User runs Ollama locally on a ThinkPad T480 CPU-only laptop.",
            },
        )

        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={
                "text": "What are the latest 2026 Qwen3.5 CPU benchmarks for my laptop setup?",
                "model": "suns3t:latest",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # Verify orchestrator saw ALL enabled tools (web, fetch, memory, time, file, media!)
        orch_payload = fake_ollama.chat_payloads[0]
        orch_sys = orch_payload["messages"][0]["content"]
        for expected_tool in (
            "web_search",
            "fetch_url",
            "memory_search",
            "current_time",
            "media_curate",
        ):
            assert expected_tool in orch_sys

        # Verify BOTH parallel tools executed and emitted tool.call / tool.result / citation
        called_tools = {d["name"] for ev, d in events if ev == "tool.call"}
        assert {"memory_search", "web_search"} <= called_tools
        assert any(ev == "citation" for ev, _ in events)

        # Verify Loop 2 synthesis prompt fused MEMORILLA memory slots + gathered web RAG
        synth_payload = fake_ollama.chat_payloads[1]
        synth_sys = synth_payload["messages"][0]["content"]
        synth_user = synth_payload["messages"][-1]["content"]
        assert "Memorilla Latent Memory" in synth_sys
        assert "12 tok/s" in synth_user

        # Verify task queue recorded the `orchestrate` task
        run_id = resp.headers["x-run-id"]
        tasks_resp = await client.get(f"/api/runs/{run_id}/tasks")
        assert tasks_resp.status_code == 200
        tasks_list = tasks_resp.json()["tasks"]
        assert any(t["kind"] == "orchestrate" and t["status"] == "done" for t in tasks_list)


@pytest.mark.asyncio
async def test_orchestrator_direct_short_circuit_and_parser_resilience(tmp_path: Path) -> None:
    """Orchestrator `direct` skips tools cleanly; parser rejects unknown tools safely."""

    async def _noop(_args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(ok=True, content="")

    tools = [
        Tool(
            id="native:web_search",
            name="web_search",
            description="search",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            handler=_noop,
        )
    ]
    catalog = build_compact_tool_catalog(tools)
    assert "web_search(query, deep=false|true)" in catalog

    # Unknown/hallucinated tool is dropped safely
    plan = parse_orchestrator_plan(
        '```json\n{"action":"tools","calls":[{"tool":"fake_tool","args":{}},{"tool":"web_search","args":{"query":"test"}}]}\n```',
        allowed_tools={t.name: t for t in tools},
    )
    assert plan is not None
    assert plan.action == "tools"
    assert len(plan.calls) == 1
    assert plan.calls[0].tool_name == "web_search"

    # End-to-end: even if orchestrator tries {"action":"direct","reason":"answered by memory"}
    # on a factual comparison, the Search-First Grounded Floor MUST enforce live web_search!
    fake_ollama = _OrchestratorFakeOllama('{"action":"direct","reason":"answered by memory"}')
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_MockWebBenchmarkTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)
    cfg = Settings(
        db_path=tmp_path / "orch_direct.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=True,
        enable_verification_pass=False,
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
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Compare Qwen3 vs Llama 3 specs", "model": "suns3t:latest"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert any(ev == "tool.call" and d["name"] == "web_search" for ev, d in events)
        assert any(ev == "message.delta" for ev, _ in events)
    await mock_http.aclose()
    await ollama.aclose()
