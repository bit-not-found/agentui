"""Tests for Local Ollama LLM Council (`consult_council` / `/council`) & abstracted thinking."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.agent.loop import _ThinkTagSplitter
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.tools.council import compute_consensus_order, parse_ranking_from_text


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for c in self._chunks:
            yield (json.dumps(c) + "\n").encode("utf-8")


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


def test_ranking_parser_and_borda_consensus() -> None:
    """Verify anonymized Response A/B/C ranking parser and Borda consensus aggregation."""
    text = (
        "Response B gives the sharpest trade-offs, Response C is most practical.\n"
        "FINAL RANKING:\n"
        "1. Response B\n"
        "2. Response C\n"
        "3. Response A\n"
    )
    parsed = parse_ranking_from_text(text)
    assert parsed == ["Response B", "Response C", "Response A"]

    order = compute_consensus_order(
        ["Response A", "Response B", "Response C"],
        [
            ["Response B", "Response C", "Response A"],
            ["Response B", "Response A", "Response C"],
        ],
    )
    assert order[0][0] == "Response B"
    assert order[0][1] == 6.0


def test_think_tag_splitter_prevents_inline_think_leak() -> None:
    """Any inline `<think>...</think>` emitted in content routes cleanly to thinking channel."""
    splitter = _ThinkTagSplitter()
    vis_all: list[str] = []
    thk_all: list[str] = []
    for chunk in [
        "<thi",
        "nk>User Request Analysis: ",
        "check Tokyo Ghoul</th",
        "ink>Here is the clean answer.",
    ]:
        v, t = splitter.feed(chunk)
        vis_all.append(v)
        thk_all.append(t)
    tv, tt = splitter.flush()
    vis_all.append(tv)
    thk_all.append(tt)

    assert "".join(vis_all) == "Here is the clean answer."
    assert "".join(thk_all) == "User Request Analysis: check Tokyo Ghoul"


@pytest.mark.asyncio
async def test_slash_council_three_stage_abstracted_pipeline_and_chairperson(
    tmp_path: Path,
) -> None:
    """`/council` runs 3 sequential deep-research members -> Peer Review -> Chairperson."""
    from core.rag.crawler import WebCrawler
    from core.rag.search import WebSearchClient

    class _CouncilFakeOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if path == "/api/tags":
                return httpx.Response(
                    200,
                    json={"models": [{"name": "qwen3.5:4b"}, {"name": "suns3t:latest"}]},
                )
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
                # Every call MUST keep think=True on Auto so thinking stays abstracted!
                assert body.get("think") is True
                sys_text = (
                    body["messages"][0]["content"]
                    if body["messages"][0]["role"] == "system"
                    else ""
                )
                user_text = body["messages"][-1]["content"]

                if body.get("tools"):
                    has_tool_res = any(m.get("role") == "tool" for m in body["messages"])
                    if not has_tool_res:
                        # Member invokes council_web_search in its autonomous loop!
                        chunks = [
                            {
                                "model": body["model"],
                                "message": {
                                    "role": "assistant",
                                    "thinking": "Brief internal reasoning kept abstracted.",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"c_{len(self.payloads)}",
                                            "function": {
                                                "name": "council_web_search",
                                                "arguments": {
                                                    "query": "SQLite WAL vs Postgres local agent",
                                                    "deep": False,
                                                },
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
                            },
                        ]
                        return httpx.Response(200, stream=_Stream(chunks))
                    content = "Research complete; ready to write verified findings."
                elif "Final Chairperson" in sys_text:
                    # Final Chairperson Synthesis (Loop 2)
                    assert "Research Council Dossier" in user_text
                    assert "Peer Review Consensus Ranking" in user_text
                    assert "Unified Verified Sources" in user_text
                    content = (
                        "**Chairperson Verdict:** Start with SQLite WAL for local zero-ops "
                        "simplicity [1], and move to PostgreSQL only when scaling "
                        "multi-node concurrency [2]."
                    )
                elif "verified findings clearly in clean Markdown" in user_text:
                    content = (
                        "### SQLite WAL vs PostgreSQL\n\n"
                        "- SQLite WAL provides zero-ops single-node persistence [1].\n"
                        "- PostgreSQL MVCC scales multi-node concurrent writes [2]."
                    )
                elif "Peer Fact-Checker" in user_text:
                    content = (
                        "- Report A cites primary documentation accurately.\n"
                        "FINAL RANKING:\n1. Response A\n2. Response B\n3. Response C"
                    )
                else:
                    content = "Unexpected fallback."

                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "thinking": "Brief internal reasoning kept abstracted.",
                            "content": content,
                        },
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "prompt_eval_count": 90,
                        "eval_count": 30,
                        "eval_duration": 500_000_000,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))
            return httpx.Response(404)

    class _DbWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://sqlite.org/wal.html",
                                "title": "Write-Ahead Logging | SQLite",
                                "content": "SQLite WAL enables concurrent readers with zero ops.",
                            },
                            {
                                "url": "https://postgresql.org/docs/current/mvcc.html",
                                "title": "Concurrency Control | PostgreSQL",
                                "content": "PostgreSQL MVCC scales multi-node concurrent writes.",
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>Database Docs</title></head><body><article>"
                    "<p>SQLite WAL mode supports single-node local agents with zero ops, "
                    "while PostgreSQL MVCC handles multi-node high-concurrency writes.</p>"
                    "</article></body></html>"
                ),
                headers={"content-type": "text/html"},
            )

    fake_ollama = _CouncilFakeOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_DbWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)
    cfg = Settings(
        db_path=tmp_path / "council.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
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
                "text": "/council SQLite vs Postgres for a local-first AI agent",
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        tool_calls = [d["name"] for n, d in events if n == "tool.call"]
        assert "consult_council" in tool_calls
        # All 3 Council Members + Peer Review emitted into their own collapsible drawers!
        stage_keys = {d.get("stage") for n, d in events if n == "agent.stage"}
        assert {"council_member_1", "council_member_2", "council_member_3"} <= stage_keys
        assert "council_peer_review" in stage_keys

        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "Chairperson Verdict" in visible
        assert "Brief internal reasoning" not in visible
        assert any(n == "thinking.delta" for n, _ in events)

    await mock_http.aclose()
    await ollama.aclose()


@pytest.mark.asyncio
async def test_gta6_stage1_containment_stub_recovery_and_memorilla_noise_filter(
    tmp_path: Path,
) -> None:
    """Reproduces the exact GTA 6 screenshot bug and verifies Stage 1 containment + recovery."""
    from core.rag.crawler import WebCrawler
    from core.rag.search import WebSearchClient

    class _StubThenChairpersonOllama(httpx.AsyncBaseTransport):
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
                if len(self.payloads) == 1:
                    # Step 1: confirm unrelated OpenClaw doc did NOT pollute the GTA 6 prompt!
                    sys_prompt = body["messages"][0]["content"]
                    assert "OpenClaw" not in sys_prompt
                    # Emit the EXACT promise-to-search stub without formal tool_calls!
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "thinking": (
                                    "Plan: 1. Perform a comprehensive live web search for "
                                    "GTA 6 reception data. Let me start with the searches."
                                ),
                                "content": (
                                    "GTA 6 Reception Analysis\n\n"
                                    "I'll search for the latest reception data, reviews, and "
                                    "community sentiment for Grand Theft Auto VI."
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

                if len(self.payloads) == 2:
                    # Step 2: Harness nudged the Research Agent to invoke its own tool call
                    # directly (NO auto-executing web_search!).
                    assert "did not invoke any tool" in body["messages"][-1]["content"]
                    assert body.get("tools")
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "thinking": "Calling web_search directly with my own query.",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_gta6_1",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": {"query": "GTA 6 critic reviews 2026"},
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
                        },
                    ]
                    return httpx.Response(200, stream=_Stream(chunks))

                # Step 3: Research Agent sees tool output and delivers the final grounded answer!
                tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
                assert tool_msgs and "96/100" in tool_msgs[-1]["content"]
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "thinking": "Synthesizing verified reviews.",
                            "content": (
                                "**GTA 6 Reception:** Critics awarded GTA 6 a 96/100 Metacritic "
                                "average praising Vice City's detail and dual protagonists [1]."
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

    class _GtaWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://ign.example.com/gta6-review",
                                "title": "GTA 6 Review Roundup 2026",
                                "content": "GTA 6 debuts to a 96/100 Metacritic average.",
                            }
                        ]
                    },
                )
            if "ign.example.com/gta6-review" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>GTA 6 Review Roundup 2026</title></head><body>"
                        "<article><h1>GTA 6 Reviews</h1><p>Grand Theft Auto VI opened to "
                        "overwhelming acclaim with a 96/100 Metacritic score, praising Vice "
                        "City's living world, Lucia and Jason's story, and technical polish.</p>"
                        "</article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404)

    fake_ollama = _StubThenChairpersonOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_GtaWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "gta6.db",
        knowledge_dir=tmp_path / "knowledge",
        proactive_grounding=True,
        enable_fast_orchestrator=False,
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
        # Seed an unrelated archived web page (just like OpenClaw in the user's screenshot!)
        await app.state.memory_store.upsert_document(
            kind="web_page",
            title="OpenClaw vs Hermes Agent Comparison",
            content="OpenClaw and Hermes Agent are Python agent frameworks for orchestration.",
            source_ref="https://agents.example.com/openclaw",
        )

        cid = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{cid}/messages",
            json={"text": "How are people receiving GTA 6", "model": "qwen3.5:4b"},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) Stage 1 search stub was CONTAINED in `agent.stage`, NEVER leaked into visible answer!
        stage_text = "".join(d.get("text", "") for n, d in events if n == "agent.stage")
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "I'll search for the latest reception data" in stage_text
        assert "I'll search for the latest reception data" not in visible
        # 2) Research Agent itself invoked web_search (NO auto-executing web_search!)
        assert "Auto-executing grounded web_search" not in stage_text
        assert any(
            n == "tool.call"
            and d["name"] == "web_search"
            and d["arguments"].get("query") == "GTA 6 critic reviews 2026"
            for n, d in events
        )
        assert "96/100 Metacritic" in visible
        assert len(fake_ollama.payloads) == 3

        # 3) Persisted conversation contains AgentStagePart so chat-switching preserves the drawer!
        detail = (await client.get(f"/api/conversations/{cid}")).json()
        all_part_types = [p["type"] for m in detail["messages"] for p in m["parts"]]
        assert "agent_stage" in all_part_types

    await mock_http.aclose()


def test_unified_dossier_keeps_all_four_searches_with_exact_global_citation_ids() -> None:
    """4 parallel web searches unify into [1]..[8] matching UI cards with ZERO dropped angles."""
    from core.agent.loop import RunManager
    from core.schemas import CitationPart

    cits = [
        CitationPart(
            title="BBC GTA 6 Reviews", source="https://www.bbc.com/reviews", snippet="TGA GOTY"
        ),
        CitationPart(
            title="IGN GTA 6 Review", source="https://www.ign.com/gta6", snippet="Car culture"
        ),
        CitationPart(
            title="Guardian Review",
            source="https://www.theguardian.com/gta6",
            snippet="Detailed world",
        ),
        CitationPart(
            title="BBC Sales $3.8bn",
            source="https://www.bbc.com/sales",
            snippet="$3.8bn single day",
        ),
        CitationPart(
            title="Yahoo Finance 60M",
            source="https://finance.yahoo.com/gta6",
            snippet="60M in 3 weeks",
        ),
        CitationPart(
            title="Yahoo Tech Reactions",
            source="https://tech.yahoo.com/gta6",
            snippet="13-year wait",
        ),
        CitationPart(
            title="Discord Player Debate", source="https://discord.com/gta6", snippet="RDR2 pacing"
        ),
        CitationPart(
            title="GTA Base Features",
            source="https://www.gtabase.com/gta6",
            snippet="Focus mechanic",
        ),
    ]
    obs = [
        (
            "web_search",
            {"query": "GTA 6 reception reviews 2026"},
            True,
            "Web RAG Evidence\n\n"
            "[1] BBC GTA 6 Reviews\nSource: https://www.bbc.com/reviews\n"
            "GTA 6 won Game of the Year at TGA with 99 Metascore.\n\n"
            "[2] IGN GTA 6 Review\nSource: https://www.ign.com/gta6\n"
            "One of the most impressive open worlds ever made.\n\n"
            "[3] Guardian Review\nSource: https://www.theguardian.com/gta6\n"
            "Extraordinarily detailed Vice City setting.",
        ),
        (
            "web_search",
            {"query": "GTA 6 sales figures 2026"},
            True,
            "Web RAG Evidence\n\n"
            "[1] BBC Sales $3.8bn\nSource: https://www.bbc.com/sales\n"
            "Record $3.8bn retail sales in a single day.\n\n"
            "[2] Yahoo Finance 60M\nSource: https://finance.yahoo.com/gta6\n"
            "Alinea estimates 60 million copies sold in three weeks.",
        ),
        (
            "web_search",
            {"query": "GTA 6 community reaction player backlash"},
            True,
            "Web RAG Evidence\n\n"
            "[1] Yahoo Tech Reactions\nSource: https://tech.yahoo.com/gta6\n"
            "13-year gap ends with mixed Metacritic user score 5.6.\n\n"
            "[2] Discord Player Debate\nSource: https://discord.com/gta6\n"
            "Players debate 30fps performance and slower RDR2 pacing.",
        ),
        (
            "web_search",
            {"query": "GTA 6 gameplay mechanics"},
            True,
            "Web RAG Evidence\n\n"
            "[1] GTA Base Features\nSource: https://www.gtabase.com/gta6\n"
            "Adds RDR2 Greet/Taunt/Defuse dialogue and Focus slowdown.",
        ),
    ]
    plan = (
        "Key angles to cover: 1. Critical reviews 2. Sales & business "
        "3. Player sentiment & backlash 4. Gameplay mechanics"
    )
    dossier = RunManager._build_research_dossier(
        user_question="Hows the reception with GTA 6 from all angles",
        research_notes=[plan],
        tool_observations=obs,
        collected_citations=cits,
        max_chars=2800,
    )
    # Every single angle & search MUST survive (Search #1 never dropped!)
    assert "[1] BBC GTA 6 Reviews (bbc.com):" in dossier
    assert "[2] IGN GTA 6 Review (ign.com):" in dossier
    assert "[3] Guardian Review (theguardian.com):" in dossier
    # Global IDs MUST match the emitted UI cards 1:1 (BBC Sales is [4], Yahoo Finance 60M is [5]!)
    assert "[4] BBC Sales $3.8bn (bbc.com):" in dossier
    assert "$3.8bn" in dossier
    assert "[5] Yahoo Finance 60M (finance.yahoo.com):" in dossier
    assert "60 million" in dossier
    assert "[6] Yahoo Tech Reactions (tech.yahoo.com):" in dossier
    assert "[7] Discord Player Debate (discord.com):" in dossier
    assert "[8] GTA Base Features (gtabase.com):" in dossier
    assert "Stage 1 Research Plan" in dossier


def test_followup_hardcore_fans_routes_to_web_search_never_direct() -> None:
    """Follow-ups on researched threads & adjective-heavy sentiment queries stay grounded."""
    from core.agent.router import route_user_turn
    from core.tools.base import Tool, ToolResult, ToolSource

    async def _noop(args: dict[str, Any], ctx: Any) -> ToolResult:
        return ToolResult(ok=True, content="ok")

    ws = Tool(
        id="native:web_search",
        name="web_search",
        description="search",
        parameters={"type": "object", "properties": {}},
        source=ToolSource.NATIVE,
        handler=_noop,
    )

    # Exact Turn 2 prompt that previously hallucinated Cyberpunk characters in direct mode!
    d1 = route_user_turn("what are the hardcore fans saying", [ws], has_recent_web_research=False)
    assert d1.mode == "tool_loop"
    assert d1.orchestrate is True
    assert any(t.name == "web_search" for t in d1.selected_tools)

    # Generic follow-up after a researched turn MUST also stay grounded!
    d2 = route_user_turn("any performance issues on PS5?", [ws], has_recent_web_research=True)
    assert d2.mode == "tool_loop"
    assert d2.orchestrate is True

    # Pure casual ack after research still stays fast direct chat
    d3 = route_user_turn("thanks, got it!", [ws], has_recent_web_research=True)
    assert d3.mode == "direct"


def test_pass2_audit_parser_extracts_corrections_blind_spots_and_dedupes_queries() -> None:
    """Verify Pass 2 JSON parser extracts corrections, blind spots, and deduplicates queries."""
    from core.agent.council_pipeline import parse_pass2_audit

    raw = (
        "```json\n"
        "{\n"
        '  "fact_checks": [\n'
        '    "Correction: Rockstar locked GTA 6 at 30fps; players found a 60fps glitch [2].",\n'
        '    "Correction: Kotaku reported GTA 6 dropped below its 99 Metascore [1]."\n'
        "  ],\n"
        '  "missing_angles": [\n'
        '    "Chapter 1 slow pacing and mandatory chores criticism from hardcore fans",\n'
        '    "Story and protagonist writing backlash compared to prior Rockstar titles"\n'
        "  ],\n"
        '  "verify_queries": [\n'
        '    "GTA 6 reception critics vs players",\n'
        '    "GTA 6 chapter 1 slow pacing complaints 2026",\n'
        '    "GTA 6 story backlash hardcore fans 2026"\n'
        "  ]\n"
        "}\n"
        "```"
    )
    audit = parse_pass2_audit(
        raw,
        prior_queries=["GTA 6 reception critics vs players"],
        max_queries=2,
    )
    assert audit is not None
    assert len(audit.fact_checks) == 2
    assert "30fps" in audit.fact_checks[0]
    assert len(audit.missing_angles) == 2
    assert "Chapter 1" in audit.missing_angles[0]
    # Duplicate prior query MUST be filtered out; both NEW queries kept!
    assert audit.verify_queries == [
        "GTA 6 chapter 1 slow pacing complaints 2026",
        "GTA 6 story backlash hardcore fans 2026",
    ]
    drawer = audit.format_for_stage_drawer()
    assert "Fact-Check & Corrections:" in drawer
    assert "Blind Spots / Missing Angles Identified:" in drawer
    assert "web_search: GTA 6 chapter 1 slow pacing complaints 2026" in drawer


@pytest.mark.asyncio
async def test_three_pass_sequential_council_fact_checks_and_runs_independent_search(
    tmp_path: Path,
) -> None:
    """End-to-end 3-Pass Sequential Council: Pass 1 -> Pass 2 fact-check + new search -> Pass 3."""
    from core.rag.crawler import WebCrawler
    from core.rag.search import WebSearchClient

    class _ThreePassCouncilOllama(httpx.AsyncBaseTransport):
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

                # Call 0: Strict temperature=0.0 Query Rewriter
                if "strict search query rewriter" in sys_text:
                    assert body["options"]["temperature"] == 0.0
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"queries": ["GTA 6 critics vs players score discrepancy 2026"]}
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

                # Call 1: Pass 1 (Initial Research Analyst) — produces a flawed initial brief!
                if "Pass 1 (Initial Research Analyst" in sys_text:
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "thinking": "Drafting Round 1 findings.",
                                "content": (
                                    "- Critics awarded a 99 Metascore [1].\n"
                                    "- Rockstar implemented a 60fps glitch frustrating players [2]."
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

                # Call 2: Pass 2 (Independent Fact-Checker) — catches error & triggers NEW search!
                if "Pass 2 (Independent Fact-Checker" in sys_text:
                    assert "Rockstar implemented a 60fps glitch" in user_text
                    audit_json = json.dumps(
                        {
                            "fact_checks": [
                                (
                                    "Fix misreading: Rockstar locked GTA 6 at 30fps; "
                                    "players found an unofficial 60fps glitch [2]."
                                ),
                                (
                                    "Fix outdated score: GTA 6 later dropped below "
                                    "99 on Metacritic [1]."
                                ),
                            ],
                            "missing_angles": [
                                (
                                    "Chapter 1 slow pacing and mandatory life-sim chores "
                                    "criticized by players"
                                )
                            ],
                            "verify_queries": ["GTA 6 chapter 1 slow pacing complaints 2026"],
                        }
                    )
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "thinking": "Auditing Pass 1 for misreadings and missed reasons.",
                                "content": audit_json,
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

                # Call 3: Pass 3 (Final Visible Answer) — MUST receive Pass 1 + Pass 2 corrections
                # AND the NEW Chapter 1 pacing source discovered by Pass 2!
                assert "Pass 1 Initial Findings" in user_text
                assert "Pass 2 Independent Fact-Check & Corrections" in user_text
                assert "Rockstar locked GTA 6 at 30fps" in user_text
                assert "Chapter 1" in user_text
                assert "grocery shopping" in user_text
                chunks = [
                    {
                        "model": body["model"],
                        "message": {
                            "role": "assistant",
                            "thinking": "Synthesizing corrected final answer.",
                            "content": (
                                "Critics initially gave GTA 6 a 99 Metascore before a later review "
                                "edged it down [1], while players pushed back on Rockstar's 30fps "
                                "lock—highlighted when fans uncovered an unofficial 60fps glitch "
                                "[2]—as well as Chapter 1's slow pacing and mandatory chores [3]."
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

    class _ThreePassWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                if "chapter" in url.lower() or "pacing" in url.lower():
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://watchmojo.example.com/gta6-complaints",
                                    "title": "10 Biggest Complaints About GTA 6",
                                    "content": (
                                        "Players criticized Chapter 1's slow pacing and tedious "
                                        "mandatory chores like grocery shopping."
                                    ),
                                }
                            ]
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://kotaku.example.com/gta6-no-longer-99",
                                "title": "GTA 6 No Longer Has a 99 on Metacritic",
                                "content": "A later review edged GTA 6 down from its 99 Metascore.",
                            },
                            {
                                "url": "https://ign.example.com/gta6-60fps-glitch",
                                "title": "Players Found a GTA 6 60fps Glitch",
                                "content": (
                                    "Rockstar locked GTA 6 at 30fps, and an unofficial 60fps "
                                    "glitch reaffirmed player frustration with the 30fps cap."
                                ),
                            },
                        ]
                    },
                )
            if "kotaku.example.com" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>GTA 6 No Longer Has a 99</title></head><body>"
                        "<article><p>GTA 6 opened at 99 on Metacritic before a later review "
                        "nudged its Metascore slightly down.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "ign.example.com" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>Players Found a GTA 6 60fps Glitch</title></head><body>"
                        "<article><p>Rockstar locked GTA 6 at 30fps on consoles, and players "
                        "uncovered an unofficial 60fps glitch that sparked debate.</p></article>"
                        "</body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "watchmojo.example.com" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>10 Biggest Complaints About GTA 6</title></head><body>"
                        "<article><p>Many players complained about Chapter 1's slow pacing and "
                        "life-sim chores such as grocery shopping and house repairs.</p></article>"
                        "</body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404)

    fake_ollama = _ThreePassCouncilOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_ThreePassWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "three_pass.db",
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
            json={
                "text": "/search GTA 6 critics vs players score discrepancy",
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) Query rewriter + all 3 sequential passes ran on SAME num_ctx (zero weight reloads!)
        assert len(fake_ollama.payloads) == 4
        ctx_values = {p["options"]["num_ctx"] for p in fake_ollama.payloads}
        assert len(ctx_values) == 1

        # 2) Pass 1 and Pass 2 streamed ONLY into their own collapsible `agent.stage` drawers!
        pass1_text = "".join(
            d.get("text", "") for n, d in events if n == "agent.stage" and d.get("stage") == "pass1"
        )
        pass2_text = "".join(
            d.get("text", "") for n, d in events if n == "agent.stage" and d.get("stage") == "pass2"
        )
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "Rockstar implemented a 60fps glitch" in pass1_text
        assert "Rockstar implemented a 60fps glitch" not in visible
        assert "Fact-Check & Corrections:" in pass2_text
        assert "GTA 6 chapter 1 slow pacing complaints 2026" in pass2_text

        # 3) Pass 2 executed its independent verification web_search tool!
        search_queries = [
            d["arguments"]["query"]
            for n, d in events
            if n == "tool.call" and d["name"] == "web_search"
        ]
        assert any("chapter 1 slow pacing" in q.lower() for q in search_queries)

        # 4) Pass 3 delivered ONE clean, corrected final answer incorporating Pass 2's findings!
        assert "30fps lock" in visible
        assert "Chapter 1's slow pacing" in visible
        assert "Step 1:" not in visible
        assert "LLM Council Consensus" not in visible

        # 5) BOTH Pass 1 and Pass 2 collapsible drawers persisted in SQLite for chat reloads!
        detail = (await client.get(f"/api/conversations/{cid}")).json()
        persisted_stage_keys = [
            p["stage"] for m in detail["messages"] for p in m["parts"] if p["type"] == "agent_stage"
        ]
        assert "pass1" in persisted_stage_keys
        assert "pass2" in persisted_stage_keys

    await mock_http.aclose()
    await ollama.aclose()
