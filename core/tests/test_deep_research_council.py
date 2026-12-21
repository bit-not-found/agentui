"""Tests for Deep-Research Sequential 3-Model Agent Council, Isolated Memorilla & Harvard Guide."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from core.agent.harvard import (
    build_harvard_source,
    classify_reputability,
    disambiguate_harvard_sources,
    format_harvard_reference_list,
)
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.memory.council_memory import CouncilMemberMemoryPool
from core.rag.crawler import WebCrawler
from core.rag.extractor import ExtractedPage, ExtractedSection
from core.rag.search import WebSearchClient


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


def test_harvard_citation_engine_reputability_disambiguation_and_references() -> None:
    """Verify reputability tiers, (Org, Year) inline disambiguation, and Harvard Reference List."""
    tier1, bonus1 = classify_reputability("www.nature.com")
    tier_edu, _ = classify_reputability("cs.stanford.edu")
    tier2, bonus2 = classify_reputability("arstechnica.com")
    tier3, bonus3 = classify_reputability("randomblog.example")
    assert tier1 == "tier1_authoritative" and tier_edu == "tier1_authoritative"
    assert tier2 == "tier2_reputable"
    assert tier3 == "tier3_general"
    assert bonus1 > bonus2 > bonus3

    s1 = build_harvard_source(
        url="https://www.nature.com/articles/s41586-026-001",
        title="Solid-State Battery Energy Density Breakthrough | Nature",
        published_at="2026-05-14T00:00:00Z",
        accessed_date="17 December 2026",
    )
    s2 = build_harvard_source(
        url="https://www.reuters.com/technology/ev-batteries-2026-08",
        title="Automakers Target 2027 Solid-State Pilots - Reuters",
        published_at="2026-08-02T00:00:00Z",
        accessed_date="17 December 2026",
    )
    s3 = build_harvard_source(
        url="https://www.reuters.com/business/battery-supply-chain-2026-11",
        title="Lithium Supply Costs Ease in Late 2026 - Reuters",
        published_at="2026-11-10T00:00:00Z",
        accessed_date="17 December 2026",
    )

    disamb = disambiguate_harvard_sources([s1, s2, s3])
    cites = [s.inline_cite for s in disamb]
    assert "(Nature, 2026)" in cites
    assert "(Reuters, 2026a)" in cites
    assert "(Reuters, 2026b)" in cites

    ref_list = format_harvard_reference_list(disamb)
    assert "Nature (2026) *Solid-State Battery Energy Density Breakthrough*." in ref_list
    assert "Available at: https://www.nature.com/articles/s41586-026-001" in ref_list
    assert "(Accessed: 17 December 2026)." in ref_list
    # Alphabetical ordering: Nature before Reuters
    assert ref_list.index("Nature (2026)") < ref_list.index("Reuters (2026a)")


@pytest.mark.asyncio
async def test_council_member_isolated_memorilla_never_pollutes_normal_archive(
    tmp_path: Path,
) -> None:
    """Each council member gets its own isolated Memorilla DB & Markdown archive."""
    pool = CouncilMemberMemoryPool(tmp_path / "council_memory")
    m1 = await pool.get_member_memory("seat1_model_alpha")
    m2 = await pool.get_member_memory("seat2_model_beta")

    page = ExtractedPage(
        url="https://www.nature.com/articles/fusion-2026",
        title="Net Energy Gain Reproducibility in Inertial Fusion",
        domain="nature.com",
        published_at="2026-04-12",
        text=(
            "Researchers reproduced net energy gain across three consecutive inertial "
            "confinement fusion shots, reaching a target gain factor of 2.4 with improved "
            "laser symmetry and cryogenic target fabrication."
        ),
        sections=[
            ExtractedSection(
                heading="Experimental Results",
                text="Target gain factor reached 2.4 across three repeated shots in 2026.",
            )
        ],
        outline=["Experimental Results"],
        word_count=32,
    )
    md_path = await m1.archive_page(page)
    assert md_path is not None
    assert Path(md_path).exists()
    assert "seat1_model_alpha" in md_path

    # Member 1 can read the FULL archived Markdown source directly
    full_doc = await m1.read_full_archived_source("https://www.nature.com/articles/fusion-2026")
    assert full_doc is not None
    assert "gain factor reached 2.4" in full_doc["content"]

    # Member 2's isolated Memorilla store does NOT contain Member 1's archive!
    m2_doc = await m2.read_full_archived_source("https://www.nature.com/articles/fusion-2026")
    assert m2_doc is None

    # Incognito ephemeral member store deletes cleanly on close
    m_inc = await pool.get_member_memory("seat1_inc", incognito=True)
    inc_root = m_inc.root_dir
    assert inc_root.exists()
    await m_inc.close()
    assert not inc_root.exists()

    await pool.close_all()


@pytest.mark.asyncio
async def test_deep_research_council_switches_3_models_sequentially_and_cites_harvard(
    tmp_path: Path,
) -> None:
    """E2E: 3 distinct models run sequentially with tools, private Memorilla & Harvard essays."""
    model_call_order: list[str] = []

    class _ThreeModelDeepCouncilOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/version":
                return httpx.Response(200, json={"version": "0.18.0"})
            if path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "model-alpha:4b"},
                            {"name": "model-beta:3b"},
                            {"name": "model-gamma:2b"},
                            {"name": "nomic-embed-text:latest"},
                        ]
                    },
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
                model_name = body["model"]
                model_call_order.append(model_name)
                sys_text = body["messages"][0]["content"]
                user_text = body["messages"][-1]["content"]

                # Autonomous coding-agent-style research tool loop inside each member!
                if body.get("tools"):
                    tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
                    if len(tool_msgs) == 0:
                        # Step 1: Member creates todo checklist + runs targeted web search!
                        q_map = {
                            "model-alpha:4b": "solid state battery energy density 2026 nature",
                            "model-beta:3b": "solid state battery cost challenges 2026",
                            "model-gamma:2b": "solid state EV timeline reuters 2026",
                        }
                        chunks = [
                            {
                                "model": model_name,
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"td_{len(self.payloads)}",
                                            "function": {
                                                "name": "council_todo",
                                                "arguments": {
                                                    "action": "add",
                                                    "items": [
                                                        "Verify primary empirical data",
                                                        "Audit full archived source",
                                                    ],
                                                },
                                            },
                                        },
                                        {
                                            "id": f"ws_{len(self.payloads)}",
                                            "function": {
                                                "name": "council_web_search",
                                                "arguments": {
                                                    "query": q_map.get(
                                                        model_name, "solid state batteries 2026"
                                                    ),
                                                    "deep": False,
                                                },
                                            },
                                        },
                                    ],
                                },
                                "done": False,
                            },
                            {
                                "model": model_name,
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                            },
                        ]
                        return httpx.Response(200, stream=_Stream(chunks))
                    if len(tool_msgs) <= 2 and model_name == "model-alpha:4b":
                        # Step 2 for Member 1: reads FULL source back from its private archive!
                        chunks = [
                            {
                                "model": model_name,
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"arch_{len(self.payloads)}",
                                            "function": {
                                                "name": "council_read_archive",
                                                "arguments": {
                                                    "query_or_url": "solid state battery"
                                                },
                                            },
                                        }
                                    ],
                                },
                                "done": False,
                            },
                            {
                                "model": model_name,
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                            },
                        ]
                        return httpx.Response(200, stream=_Stream(chunks))
                    # Done gathering evidence -> emit clean findings or hand off
                    content = f"{model_name} completed multi-source empirical research."
                elif "Final Chairperson" in sys_text:
                    # Final Chairperson Synthesis (Loop 2) — receives Unified Verified Sources!
                    assert "Unified Verified Sources" in user_text
                    assert "[1]" in user_text
                    assert "Do NOT add a `## References`" in user_text
                    content = (
                        "### Solid-State Batteries in 2026\n\n"
                        "- **Lab Breakthrough:** Sulfide solid-state cells reached 500 Wh/kg in "
                        "2026 trials [2].\n"
                        "- **Manufacturing Hurdles:** Dry-room assembly costs and dendrites "
                        "remain key scaling bottlenecks [3].\n"
                        "- **Timeline:** Automakers are running pilot lines with initial EV "
                        "deployments targeted for 2027 [1][4]."
                    )
                elif "verified findings clearly in clean Markdown" in user_text:
                    # Warm-KV member closing turn (same thread, no essay boilerplate!)
                    if model_name == "model-alpha:4b":
                        content = (
                            "### Core Empirical Findings\n"
                            "- Sulfide solid-state cells achieved 500 Wh/kg energy density in "
                            "2026 lab trials [1].\n"
                            "- Automaker pilot production lines are scaling for 2027 [2]."
                        )
                    elif model_name == "model-beta:3b":
                        content = (
                            "### Manufacturing & Cost Limitations\n"
                            "- Dendrite formation at high current densities and dry-room assembly "
                            "costs remain primary bottlenecks [1]."
                        )
                    else:
                        content = (
                            "### Commercialization Timeline\n"
                            "- Automakers expect limited premium EV launches in 2027 before "
                            "broader adoption post-2030 [1]."
                        )
                elif "Peer Fact-Checker" in user_text:
                    content = (
                        "- Report A provides rigorous lab figures.\n"
                        "- Report B adds essential cost and dendrite counter-evidence.\n"
                        "- Report C anchors realistic commercialization timelines.\n"
                        "FINAL RANKING:\n1. Response A\n2. Response B\n3. Response C"
                    )
                else:
                    content = "Unexpected fallback."

                chunks = [
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": content},
                        "done": False,
                    },
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                ]
                return httpx.Response(200, stream=_Stream(chunks))
            return httpx.Response(404)

    class _ReputableWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                q = parse_qs(urlparse(url).query).get("q", [""])[0].lower()
                if "cost" in q or "challenges" in q:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://www.technologyreview.com/solid-state-cost-2026",
                                    "title": "Solid-State Cost Hurdles | MIT Technology Review",
                                    "content": "Dendrite and dry-room costs remain steep.",
                                },
                                {
                                    "url": "https://www.reuters.com/technology/solid-state-pilot-2026",
                                    "title": "Automakers Pilot Solid-State Lines - Reuters",
                                    "content": "Pilot production scales slowly through 2027.",
                                },
                            ]
                        },
                    )
                if "timeline" in q or "commercialization" in q:
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://www.bbc.com/news/ev-solid-state-2026",
                                    "title": "EV Battery Roadmap - BBC News",
                                    "content": "Limited premium EV launches expected in 2027.",
                                },
                                {
                                    "url": "https://www.reuters.com/technology/solid-state-pilot-2026",
                                    "title": "Automakers Pilot Solid-State Lines - Reuters",
                                    "content": "Automakers target 2027 pilot EV fleets.",
                                },
                            ]
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://www.nature.com/articles/solid-state-500-2026",
                                "title": "500 Wh/kg Sulfide Solid-State Cells | Nature",
                                "content": "Peer-reviewed cells achieved 500 Wh/kg in 2026.",
                            },
                            {
                                "url": "https://www.reuters.com/technology/solid-state-pilot-2026",
                                "title": "Automakers Pilot Solid-State Lines - Reuters",
                                "content": "Industry pilots target 2027 deployment.",
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>Reputable Solid-State Report 2026</title></head><body>"
                    "<article><p>In 2026, peer-reviewed sulfide solid-state battery cells reached "
                    "500 Wh/kg energy density, though dry-room manufacturing cost and dendrite "
                    "challenges keep mass-market EV commercialization targeted after 2027 pilot "
                    "runs across major automakers.</p></article></body></html>"
                ),
                headers={"content-type": "text/html"},
            )

    fake_ollama = _ThreeModelDeepCouncilOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_ReputableWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "deep_council.db",
        knowledge_dir=tmp_path / "normal_knowledge",
        council_memory_dir=tmp_path / "council_memory",
        council_models="model-alpha:4b,model-beta:3b,model-gamma:2b",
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
                "text": "/council State of solid-state batteries in 2026",
                "model": "model-alpha:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) All 3 distinct chat models ran SEQUENTIALLY (embedding model excluded!)
        assert "model-alpha:4b" in model_call_order
        assert "model-beta:3b" in model_call_order
        assert "model-gamma:2b" in model_call_order
        assert "nomic-embed-text:latest" not in model_call_order
        # Strict sequential switching: alpha finishes before beta starts, beta before gamma!
        first_beta = model_call_order.index("model-beta:3b")
        first_gamma = model_call_order.index("model-gamma:2b")
        assert first_beta > 0
        assert first_gamma > first_beta

        # 2) Council searches were archived ONLY in isolated per-member Council memory,
        #    NEVER polluting the user's normal archive!
        normal_web_docs = await app.state.memory_store.list_documents(kind="web_page")
        assert normal_web_docs == []
        council_dirs = [p.name for p in (tmp_path / "council_memory").iterdir() if p.is_dir()]
        assert len(council_dirs) == 3

        # 3) All 3 member essays + peer review streamed into collapsible drawers & persisted!
        detail = (await client.get(f"/api/conversations/{cid}")).json()
        persisted_stages = [
            p["stage"] for m in detail["messages"] for p in m["parts"] if p["type"] == "agent_stage"
        ]
        assert "council_member_1" in persisted_stages
        assert "council_member_2" in persisted_stages
        assert "council_member_3" in persisted_stages
        assert "council_peer_review" in persisted_stages

        # 4) Live council tool_call & tool_result pills emitted for searches & archive reads!
        tool_call_names = [d["name"] for n, d in events if n == "tool.call"]
        assert "council_web_search" in tool_call_names
        assert "council_read_archive" in tool_call_names
        assert any(n == "tool.result" for n, _ in events)

        # 5) Final Chairperson uses clean normal Markdown + inline [1]/[2] citations, NO References!
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "[1]" in visible and "[2]" in visible
        assert "## References" not in visible
        assert "### References" not in visible
        # Clickable citation cards emitted in exact matching order!
        emitted_cits = [d["source"] for n, d in events if n == "citation"]
        assert len(emitted_cits) >= 3
        assert "https://www.reuters.com/technology/solid-state-pilot-2026" in emitted_cits

    await mock_http.aclose()
    await ollama.aclose()


@pytest.mark.asyncio
async def test_council_defaults_to_selected_dropdown_model_zero_weight_swaps(
    tmp_path: Path,
) -> None:
    """By default, all 3 Council members run on the user's selected dropdown model (no swaps)."""
    from core.agent.council_agent import resolve_council_members
    from core.llm.models import ModelManager

    class _MultiInstalledOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": []})
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {"name": "selected-dropdown:4b"},
                            {"name": "other-model-1:7b"},
                            {"name": "other-model-2:3b"},
                        ]
                    },
                )
            return httpx.Response(404)

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(
            base_url="http://127.0.0.1:11434", transport=_MultiInstalledOllama()
        ),
    )
    mm = ModelManager(ollama)
    cfg = Settings(db_path=tmp_path / "warm.db")

    # Default mode='auto' with no explicit models override -> ALL 3 seats use dropdown model!
    members = await resolve_council_members(
        model_manager=mm,
        settings=cfg,
        active_model="selected-dropdown:4b",
    )
    assert len(members) == 3
    assert {m.model for m in members} == {"selected-dropdown:4b"}
    assert len({m.memory_key for m in members}) == 3  # 3 isolated per-seat Memorilla stores!

    # Explicit mode='models' switches across all 3 installed models!
    multi = await resolve_council_members(
        model_manager=mm,
        settings=cfg,
        active_model="selected-dropdown:4b",
        mode="models",
    )
    assert [m.model for m in multi] == [
        "selected-dropdown:4b",
        "other-model-1:7b",
        "other-model-2:3b",
    ]
    await ollama.aclose()


def test_extract_question_pieces_and_corroboration_beats_scholar_only_bias() -> None:
    """Multi-part questions split into pieces; corroborated facts beat scholar-only bias."""
    from core.agent.council_agent import extract_question_pieces
    from core.agent.harvard import rank_sources_by_corroboration
    from core.rag.query_analyzer import get_datetime_context

    dt = get_datetime_context("UTC")

    # 1. Multi-question user prompt breaks down into every distinct sub-question!
    multi_q = (
        "How is GTA 6 selling globally? "
        "What are players complaining about on PS5? "
        "How does the story compare to RDR2?"
    )
    pieces = extract_question_pieces(
        multi_q, dt=dt, seat_angle="independent analysis", max_pieces=3
    )
    assert len(pieces) == 3
    joined = " | ".join(pieces).lower()
    assert "selling" in joined or "sales" in joined
    assert "ps5" in joined or "complaining" in joined
    assert "rdr2" in joined or "story" in joined

    # 2. Cross-search factual corroboration beats a loosely related .edu / scholar page!
    s_corrob1 = build_harvard_source(
        url="https://gamesblog.example.com/gta6-sales-2026",
        title="GTA 6 Launch Sales Reach 60 Million on PS5 and Xbox",
        published_at="2026-12-05",
    )
    s_corrob2 = build_harvard_source(
        url="https://industrytracker.example.net/gta6-revenue-2026",
        title="GTA 6 Hits 60 Million Copies and $3.8bn Day One",
        published_at="2026-12-06",
    )
    s_corrob3 = build_harvard_source(
        url="https://gamingnews.example.org/gta6-ps5-breakdown",
        title="PS5 Leads 60 Million GTA 6 Sales in Three Weeks",
        published_at="2026-12-07",
    )
    s_scholar_loose = build_harvard_source(
        url="https://cs.stanford.edu/papers/video-game-economics-2019",
        title="Historical Video Game Industry Trends",
        published_at="2019-03-01",
    )

    evidence = {
        s_corrob1.url: (
            s_corrob1,
            "GTA 6 sold 60 million copies in three weeks after its Nov 19, 2026 launch, "
            "earning $3.8bn on day one across PS5 and Xbox Series.",
        ),
        s_corrob2.url: (
            s_corrob2,
            "Alinea estimates 60 million copies of GTA 6 sold in three weeks, following "
            "$3.8bn day-one retail sales across PS5 and Xbox Series.",
        ),
        s_corrob3.url: (
            s_corrob3,
            "PlayStation 5 led GTA 6 sales as total copies neared 60 million in three weeks "
            "after the $3.8bn launch day.",
        ),
        s_scholar_loose.url: (
            s_scholar_loose,
            "Open world video games have grown steadily since 2010 in digital retail markets.",
        ),
    }

    ranked = rank_sources_by_corroboration(
        evidence,
        query="GTA 6 2026 launch sales PS5 60 million copies",
        url_hit_counts={s_corrob1.url: 3, s_corrob2.url: 2, s_scholar_loose.url: 1},
    )
    # All 3 corroborated, directly relevant factual sources MUST outrank the loose .edu paper!
    top3_urls = [item[0] for item in ranked[:3]]
    assert s_scholar_loose.url not in top3_urls
    assert ranked[0][4] >= 2  # corroborated across >= 2 other independent domains!


@pytest.mark.asyncio
async def test_council_model_first_kv_warm_vetting_and_citation_remapping(
    tmp_path: Path,
) -> None:
    """Council is model-first (no blind pre-search), KV-warm (append-only), vets 1-search stops,
    remaps inline [N] citations accurately, and never appends a References list."""
    from core.agent.council_agent import remap_member_citations, strip_references_section

    # Unit check: inline citation remapping + trailing References stripping
    remapped = remap_member_citations(
        "Sales hit 60M [1] while critics praised visuals [2].\n\n## References\n- Foo",
        {1: "https://example.com/sales", 2: "https://example.com/reviews"},
        {"https://example.com/reviews": 1, "https://example.com/sales": 3},
    )
    cleaned_remapped = strip_references_section(remapped)
    assert cleaned_remapped == "Sales hit 60M [3] while critics praised visuals [1]."

    search_calls_before_first_llm = 0
    llm_called = False

    class _ModelFirstKvWarmOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.step1_user_prompts: list[str] = []
            self.vet_nudges_seen = 0
            self.tool_msg_snapshots: list[list[str]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal llm_called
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
                llm_called = True
                body = json.loads(request.content.decode("utf-8"))
                sys_text = body["messages"][0]["content"]
                user_text = body["messages"][-1]["content"]

                if body.get("tools"):
                    tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
                    if len(tool_msgs) == 0:
                        # Step 1 MUST be lean & model-first (no blind Phase 1 pre-search dump!)
                        self.step1_user_prompts.append(user_text)
                        assert "Phase 1 Baseline Knowledge" not in user_text
                        assert len(user_text) < 400
                        chunks = [
                            {
                                "model": body["model"],
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"s1_ws_{len(self.step1_user_prompts)}",
                                            "function": {
                                                "name": "council_web_search",
                                                "arguments": {
                                                    "query": "AI data center power demand 2026"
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
                    if (
                        len(tool_msgs) == 1
                        and "Before finalizing, question what you just found" not in user_text
                    ):
                        # Simulate model trying to stop after just 1 search -> harness MUST nudge!
                        self.tool_msg_snapshots.append([str(tool_msgs[0]["content"])])
                        content = "Initial search looks good, ready to conclude."
                    elif (
                        len(tool_msgs) == 1
                        and "Before finalizing, question what you just found" in user_text
                    ):
                        # Harness nudged us! Verify prior tool message was NOT mutated (KV warm!)
                        self.vet_nudges_seen += 1
                        assert str(tool_msgs[0]["content"]) == self.tool_msg_snapshots[-1][0]
                        assert "[compacted]" not in str(tool_msgs[0]["content"])
                        chunks = [
                            {
                                "model": body["model"],
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"s2_ws_{self.vet_nudges_seen}",
                                            "function": {
                                                "name": "council_web_search",
                                                "arguments": {
                                                    "query": "utilities nuclear gas AI grid 2026"
                                                },
                                            },
                                        },
                                        {
                                            "id": f"s2_url_{self.vet_nudges_seen}",
                                            "function": {
                                                "name": "council_fetch_url",
                                                "arguments": {
                                                    "url": "https://www.reuters.com/energy/ai-grid-2026"
                                                },
                                            },
                                        },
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
                    else:
                        # Model now has >=2 searches + full fetch -> writes clean grounded findings
                        # directly inside the warm KV thread (ZERO extra cold pass needed)!
                        assert "[compacted]" not in str(tool_msgs[0]["content"])
                        content = (
                            "### AI Data Center Power & Utility Response (2026)\n\n"
                            "- **Grid Surge:** Independent trackers confirm AI clusters drove "
                            "sharp regional electricity demand growth in 2026 [1].\n"
                            "- **Utility Strategy:** Power providers are signing nuclear restarts "
                            "and gas expansion deals to stabilize grids [1][2].\n\n"
                            "### References\n- Accidental ref that must be stripped automatically."
                        )
                elif "Final Chairperson" in sys_text:
                    assert "Unified Verified Sources" in user_text
                    assert "Accidental ref that must be stripped" not in user_text
                    content = (
                        "### AI Data Center Power Impact in 2026\n\n"
                        "- **Demand Growth:** AI data centers accelerated regional electricity "
                        "demand across North America and Europe in 2026 [1].\n"
                        "- **Utility Response:** Utilities are pairing grid upgrades with nuclear "
                        "and gas capacity agreements to keep pace [1][2]."
                    )
                elif "Peer Fact-Checker" in user_text:
                    content = (
                        "- Strong multi-source corroboration across all three angles.\n"
                        "FINAL RANKING:\n1. Response A\n2. Response B\n3. Response C"
                    )
                else:
                    content = "OK"

                chunks = [
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": content},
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

    class _GridWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal search_calls_before_first_llm
            url = str(request.url)
            if "searxng.test/search" in url:
                if not llm_called:
                    search_calls_before_first_llm += 1
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://www.reuters.com/energy/ai-grid-2026",
                                "title": "AI Data Centers Drive 2026 Grid Demand - Reuters",
                                "content": "AI data center electricity usage surged in 2026.",
                            },
                            {
                                "url": "https://www.bbc.com/news/ai-energy-2026",
                                "title": "How AI Power Demand Strains Grids - BBC News",
                                "content": "Utilities expand nuclear and gas for AI clusters.",
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>AI Grid Demand 2026</title></head><body><article>"
                    "<p>Independent energy trackers confirm AI data centers accelerated "
                    "electricity demand in 2026, prompting grid upgrades and nuclear power "
                    "agreements across North America and Europe.</p></article></body></html>"
                ),
                headers={"content-type": "text/html"},
            )

    fake_ollama = _ModelFirstKvWarmOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_GridWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    cfg = Settings(
        db_path=tmp_path / "model_first.db",
        knowledge_dir=tmp_path / "normal_knowledge",
        council_memory_dir=tmp_path / "council_memory",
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
                "text": (
                    "/council How much power do AI data centers use in 2026? "
                    "How are utilities responding?"
                ),
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1) ZERO blind searches ran before the model read the query on Step 1!
        assert search_calls_before_first_llm == 0
        assert len(fake_ollama.step1_user_prompts) == 3

        # 2) Harness caught each member's 1-search stop and nudged it in the same KV-warm thread!
        assert fake_ollama.vet_nudges_seen == 3

        # 3) Every member ran >=2 searches + full URL fetch!
        ws_calls = [d for n, d in events if n == "tool.call" and d["name"] == "council_web_search"]
        fetch_calls = [
            d for n, d in events if n == "tool.call" and d["name"] == "council_fetch_url"
        ]
        assert len(ws_calls) >= 6
        assert len(fetch_calls) == 3

        # 4) Clean normal formatting with inline [1]/[2] citations and NO References section!
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "[1]" in visible and "[2]" in visible
        assert "References" not in visible

        # 5) Normal user archive remains 100% untouched!
        assert await app.state.memory_store.list_documents(kind="web_page") == []

    await mock_http.aclose()
    await ollama.aclose()
