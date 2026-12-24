"""Targeted tests for the 6 Research Agent accuracy & grounding fixes.

1. Canonical SourceRegistry (stable IDs, URL param stripping, no raw URLs in LLM prompts)
2. Clean fetch_url extraction (trafilatura, reference/footer stripping, top 3-5 scored chunks)
3. Strict temperature=0.0 query rewriter, comparison year injection, tightened recency classifier
4. Clean tool output (entity-gated deeper links, login-wall/boilerplate snippet filtering)
5. Structured Stage 1 Research Agent (temp=0.0 strict JSON, no <think>/tool traces, max 1 retry,
   winning source_ids snippet handoff)
6. Prompt grounding & recency precedence (<evidence> at end of prompt, no ~ guessing, evidence wins)
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from core.agent.council_pipeline import parse_stage1_research_result
from core.agent.query_rewriter import parse_rewritten_queries
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.rag.chunker import estimate_tokens, score_and_select_chunks
from core.rag.crawler import WebCrawler, select_relevant_links
from core.rag.extractor import extract_html, is_boilerplate_snippet
from core.rag.query_analyzer import (
    analyze_query,
    get_datetime_context,
    inject_comparison_year,
    sanitize_search_query,
)
from core.rag.retriever import WebRagStore, is_fresh_query
from core.rag.search import WebSearchClient
from core.rag.sources import SourceRegistry, strip_url_query_params
from core.store.db import Database
from core.tools.base import ToolContext
from core.tools.native import register_native_tools
from core.tools.registry import ToolRegistry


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


# ---------------------------------------------------------------------------
# Fix 1: Canonical Source Registry & URL Hygiene
# ---------------------------------------------------------------------------


def test_source_registry_deduplicates_normalized_urls_and_strips_tracking_params() -> None:
    reg = SourceRegistry()
    r1 = reg.register(
        "https://www.example.com/articles/zen5/?utm_source=twitter&sig=abc123",
        title="Zen 5 Review",
        snippet="AMD Zen 5 IPC gains.",
        passage="Full passage about AMD Zen 5 IPC gains.",
    )
    # Same URL with different tracking query params & trailing slash -> SAME stable ID "1"
    r1_dup = reg.register(
        "https://example.com/articles/zen5?fbclid=xyz999#section",
        title="Zen 5 Review",
        snippet="Longer snippet with more detail on Zen 5 IPC gains.",
    )
    r2 = reg.register(
        "https://docs.other.org/benchmarks?token=secret",
        title="Benchmark Suite",
        passage="Geekbench 6 scores for Ryzen 9000.",
    )

    assert r1.id == "1"
    assert r1_dup.id == "1"
    assert r2.id == "2"
    assert len(reg) == 2
    assert r1.url == "https://www.example.com/articles/zen5/"
    assert "?" not in r1.url
    assert "?" not in r2.url
    assert strip_url_query_params("https://site.com/p?a=1&b=2#top") == "https://site.com/p"

    # Lookup by canonical IDs preserves exact IDs without re-numbering
    picked = reg.lookup_many(["2"])
    assert len(picked) == 1
    assert picked[0].id == "2"
    assert picked[0].domain == "docs.other.org"


# ---------------------------------------------------------------------------
# Fix 2: Clean fetch_url Extraction (trafilatura) & Top 3-5 Scored Chunks
# ---------------------------------------------------------------------------


def test_trafilatura_extraction_strips_navbar_references_and_retrieved_footers() -> None:
    html = """
    <html>
      <head><title>Vulkan Graphics API - Encyclopedia</title></head>
      <body>
        <nav>Main Page | Contents | Current Events | Log In or Create Account</nav>
        <main>
          <article>
            <h1>Vulkan</h1>
            <p>Vulkan is a low-overhead, cross-platform API and open standard for 3D graphics
               and computing developed by the Khronos Group. It targets high-performance
               real-time 3D graphics applications such as video games and interactive media.</p>
            <p>Compared to OpenGL and Direct3D 11, Vulkan offers lower CPU overhead and more
               direct control over GPU command buffers, memory allocation, and synchronization.</p>
            <div class="reflist">
              <h2>References</h2>
              <ol>
                <li>^ "Khronos Launches Vulkan 1.0". Retrieved 16 February 2016.
                    Archived from the original on 20 February 2016.</li>
                <li>^ "Vulkan 1.3 Specification". Retrieved 25 January 2022.</li>
              </ol>
            </div>
          </article>
        </main>
        <footer>Privacy policy | Terms of Use | © 2026 Wiki Foundation</footer>
      </body>
    </html>
    """
    page = extract_html("https://encyclopedia.example.org/wiki/Vulkan", html)
    assert "Khronos Group" in page.text
    assert "command buffers" in page.text
    assert "Retrieved 16 February 2016" not in page.text
    assert "Archived from the original" not in page.text
    assert "Log In or Create Account" not in page.text
    assert "Privacy policy" not in page.text


@pytest.mark.asyncio
async def test_fetch_url_chunks_into_300_500_tokens_and_returns_only_top_relevant_chunks(
    tmp_path: Path,
) -> None:
    # Build a large 12-section article where only section 9 discusses thermal paste & VRM temps
    filler_para = (
        "This section covers general historical packaging materials, retail box dimensions, "
        "regional shipping logistics, warranty registration steps, and accessory cables "
        "included inside standard desktop hardware shipments over the past decade. "
    ) * 14  # ~340 tokens per section
    target_para = (
        "Thermal testing shows the ThinkPad T480 VRM temperatures drop by 14 degrees Celsius "
        "when using Honeywell PTM7950 phase-change thermal pad instead of factory paste. "
        "Sustained CPU package power climbs from 15W to 28W under Cinebench R23 load. "
    ) * 10

    sec_html = []
    for i in range(1, 13):
        if i == 9:
            sec_html.append(f"<h2>ThinkPad T480 VRM Thermal Pad Testing</h2><p>{target_para}</p>")
        else:
            sec_html.append(f"<h2>Shipping & Packaging Section {i}</h2><p>{filler_para}</p>")

    big_html = (
        "<html><head><title>Hardware Review</title></head><body><article>"
        f"<h1>Complete Hardware Review</h1>{''.join(sec_html)}"
        "<h2>References</h2><p>^ Retrieved 10 March 2025. Archived from the original.</p>"
        "</article></body></html>"
    )

    class _LongPageTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=big_html, headers={"content-type": "text/html"})

    page = extract_html("https://hw.example.com/review?utm_medium=rss", big_html)
    scored = score_and_select_chunks(
        page,
        "ThinkPad T480 Honeywell PTM7950 VRM temperature",
        min_tokens=300,
        max_tokens=500,
        top_k=5,
    )
    assert 3 <= len(scored) <= 5
    assert "PTM7950" in scored[0].content
    assert all(estimate_tokens(ch.content) <= 560 for ch in scored)

    # Also test end-to-end via fetch_url tool with shared SourceRegistry
    db = Database(tmp_path / "fetch_chunks.db")
    await db.open()
    rag = WebRagStore(db)
    http = httpx.AsyncClient(transport=_LongPageTransport())
    crawler = WebCrawler(http_client=http, skip_ssrf_check=True, enable_browser_render=False)
    registry = ToolRegistry()
    register_native_tools(
        registry,
        settings=Settings(db_path=tmp_path / "fetch_chunks.db"),
        rag_store=rag,
        crawler=crawler,
    )
    source_reg = SourceRegistry()
    # Pre-register source #1 so fetch_url MUST assign ID "2" (never re-number to [1]!)
    source_reg.register("https://first.example.com/prior", title="Prior Source")
    emitted_cits: list[dict[str, Any]] = []

    async def _emit(ev: Any) -> None:
        if ev.event == "citation":
            emitted_cits.append(ev.data)

    async def _ask(*_a: Any) -> bool:
        return True

    ctx = ToolContext(
        emit=_emit,
        ask=_ask,
        user={},
        conversation_id="c1",
        history=[],
        source_registry=source_reg,
    )
    fu = registry.get("fetch_url")
    assert fu is not None
    res = await fu.run(
        {
            "url": "https://hw.example.com/review?utm_medium=rss&sig=secret",
            "question": "ThinkPad T480 Honeywell PTM7950 VRM temperature",
        },
        ctx,
    )
    assert res.ok is True
    assert "[2]" in res.content
    assert "PTM7950" in res.content
    assert "utm_medium" not in res.content
    assert "sig=secret" not in res.content
    assert "Retrieved 10 March 2025" not in res.content
    assert "Returned chunks: 5" in res.content
    # Citation carries canonical ID "2" and stripped clean URL
    assert len(emitted_cits) == 1
    assert emitted_cits[0]["id"] == "2"
    assert emitted_cits[0]["source"] == "https://hw.example.com/review"

    await http.aclose()
    await db.close()


# ---------------------------------------------------------------------------
# Fix 3: Strict Query Rewriting, Comparison Year Injection, Tightened Recency
# ---------------------------------------------------------------------------


def test_recency_classifier_does_not_trigger_on_static_game_and_injects_comparison_year() -> None:
    dt = get_datetime_context("UTC")

    # Static uses of "game" or "score" must NOT trigger live-score recency / full_fetch!
    for static_q in (
        "how does the game chess work",
        "board game mechanics deck building",
        "game theory nash equilibrium",
        "how is a credit score calculated",
    ):
        a = analyze_query(static_q, timezone_name="UTC")
        assert a.needs_fresh is False, f"False positive recency for: {static_q}"
        assert a.is_temporal is False, f"False positive temporal for: {static_q}"
        assert is_fresh_query(static_q) is False

    # Genuine live sports score queries SHOULD still trigger recency
    live_sports = analyze_query("NBA live score Lakers vs Celtics", timezone_name="UTC")
    assert live_sports.needs_fresh is True

    # Comparison queries referencing current/standard/latest/new MUST inject current year!
    comp_q = inject_comparison_year("compare current MacBook Air vs standard ThinkPad X1", dt)
    assert str(dt.year) in comp_q
    comp_new = analyze_query("compare new RTX GPU vs latest Radeon", timezone_name="UTC")
    assert str(dt.year) in comp_new.enriched_query

    # Raw conversational sentence sanitized into clean standalone keywords (never raw/truncated)
    sanitized = sanitize_search_query(
        "Can you please tell me what is the difference between the current USB standard "
        "and new Thunderbolt?",
        dt=dt,
    )
    assert not sanitized.lower().startswith("can you")
    assert "?" not in sanitized
    assert str(dt.year) in sanitized

    # Query rewriter parser parses strict JSON and injects year when needed
    rewritten = parse_rewritten_queries(
        json.dumps({"queries": ["current PCIe standard vs new PCIe bandwidth"]}),
        fallback_question="compare current PCIe standard vs new PCIe",
        dt=dt,
    )
    assert len(rewritten) == 1
    assert str(dt.year) in rewritten[0]


# ---------------------------------------------------------------------------
# Fix 4: Clean Tool Output (Entity-Gated Deeper Links & Boilerplate Drop)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_clean_tool_output_drops_boilerplate_and_unrelated_deeper_links(
    tmp_path: Path,
) -> None:
    assert is_boilerplate_snippet("Log In or Create Account to continue viewing this page") is True
    assert is_boilerplate_snippet("Verify Your Email Address to unlock full access") is True
    assert (
        is_boilerplate_snippet("PostgreSQL 17 improves vacuum memory management by 20x.") is False
    )

    class _NoisySearchTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://wall.example.com/gate?utm_source=x",
                                "title": "Log In or Create Account",
                                "content": "Verify Your Email Address or Log In or Create Account.",
                            },
                            {
                                "url": "https://pg.example.com/release-17?ref=hn",
                                "title": "PostgreSQL 17 Release Highlights",
                                "content": (
                                    "PostgreSQL 17 introduces TidStore for 20x lower vacuum memory "
                                    "usage and streaming I/O improvements."
                                ),
                            },
                        ]
                    },
                )
            if "pg.example.com" in url:
                html = (
                    "<html><head><title>PostgreSQL 17 Release Highlights</title></head>"
                    "<body><article><h1>PostgreSQL 17</h1>"
                    "<p>PostgreSQL 17 introduces TidStore for 20x lower vacuum memory usage "
                    "and faster streaming I/O for sequential scans across large tables.</p>"
                    '<a href="https://ads.example.org/best-coffee-makers">'
                    "Best Coffee Makers Guide</a>"
                    '<a href="https://pg.example.com/postgresql-17-vacuum-benchmarks">'
                    "PostgreSQL 17 Vacuum Benchmarks</a>"
                    "</article></body></html>"
                )
                return httpx.Response(200, text=html, headers={"content-type": "text/html"})
            return httpx.Response(404)

    # Unrelated deeper link (coffee makers) must be excluded; entity-sharing link kept
    p_test = extract_html(
        "https://pg.example.com/release-17",
        "<html><body><article><p>PostgreSQL 17 release notes.</p>"
        '<a href="https://ads.example.org/best-coffee-makers">Best Coffee Makers Guide</a>'
        '<a href="https://pg.example.com/postgresql-17-vacuum-benchmarks">'
        "PostgreSQL 17 Vacuum Benchmarks</a></article></body></html>",
    )
    links = select_relevant_links(
        [p_test],
        "PostgreSQL 17 vacuum performance",
        visited_urls={"https://pg.example.com/release-17"},
        internal_only=False,
        max_links=5,
        require_entity_overlap=True,
    )
    assert all("coffee" not in lk.url for lk in links)
    assert any("postgresql-17-vacuum-benchmarks" in lk.url for lk in links)

    # Full web_search drops login-wall hit and omits raw ?ref=hn query string
    db = Database(tmp_path / "clean_ws.db")
    await db.open()
    rag = WebRagStore(db)
    http = httpx.AsyncClient(transport=_NoisySearchTransport())
    sc = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=http,
    )
    crawler = WebCrawler(http_client=http, skip_ssrf_check=True, enable_browser_render=False)
    reg = ToolRegistry()
    register_native_tools(
        reg,
        settings=Settings(db_path=tmp_path / "clean_ws.db"),
        rag_store=rag,
        search_client=sc,
        crawler=crawler,
    )
    cits: list[dict[str, Any]] = []

    async def _emit(ev: Any) -> None:
        if ev.event == "citation":
            cits.append(ev.data)

    async def _ask(*_a: Any) -> bool:
        return True

    ctx = ToolContext(
        emit=_emit,
        ask=_ask,
        user={},
        conversation_id="c1",
        history=[],
        source_registry=SourceRegistry(),
    )
    res = await reg.get("web_search").run({"query": "PostgreSQL 17 vacuum TidStore"}, ctx)
    assert res.ok is True
    assert "Log In or Create Account" not in res.content
    assert "Verify Your Email Address" not in res.content
    assert "coffee-makers" not in res.content
    assert "?ref=hn" not in res.content
    assert "TidStore" in res.content
    assert all("?" not in c["source"] for c in cits)

    await http.aclose()
    await db.close()


# ---------------------------------------------------------------------------
# Fix 5 & Fix 6: Structured Stage 1 JSON, Max 1 Retry, Winning Snippets Only,
# No <think>/Stale Traces in Stage 1, <evidence> at End + Recency Precedence
# ---------------------------------------------------------------------------


def test_parse_stage1_research_result_strict_json_and_id_validation() -> None:
    raw = json.dumps(
        {
            "status": "missing",
            "finding": "Model X ships with 24GB VRAM.",
            "correction": "Earlier turn stated 16GB; verified spec is 24GB.",
            "source_ids": ["1", "99", "2"],
            "retry_query": "Model X memory bandwidth specs 2026",
        }
    )
    parsed = parse_stage1_research_result(raw, valid_source_ids={"1", "2"})
    assert parsed.status == "missing"
    assert parsed.finding == "Model X ships with 24GB VRAM."
    assert parsed.correction == "Earlier turn stated 16GB; verified spec is 24GB."
    # Hallucinated source ID "99" is stripped!
    assert parsed.source_ids == ["1", "2"]
    assert parsed.retry_query == "Model X memory bandwidth specs 2026"


@pytest.mark.asyncio
async def test_e2e_structured_stage1_retry_cap_winning_snippets_and_end_evidence(
    tmp_path: Path,
) -> None:
    """Verify full E2E pipeline: temp=0.0 rewriter -> Stage 1 JSON (max 1 retry) ->
    only winning snippets in final <evidence> at end of prompt -> recency precedence."""
    stage1_calls: list[dict[str, Any]] = []
    final_synth_payloads: list[dict[str, Any]] = []
    seen_searx_queries: list[str] = []

    class _StructuredAgentOllama(httpx.AsyncBaseTransport):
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
                sys_text = body["messages"][0]["content"]
                user_text = body["messages"][-1]["content"]

                # 1. Strict temperature=0.0 Query Rewriter
                if "strict search query rewriter" in sys_text:
                    assert body["options"]["temperature"] == 0.0
                    return httpx.Response(
                        200,
                        stream=_Stream(
                            [
                                {
                                    "model": body["model"],
                                    "message": {
                                        "role": "assistant",
                                        "content": json.dumps(
                                            {"queries": ["WidgetPro X2 battery life specs 2026"]}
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
                        ),
                    )

                # 2. Stage 1 Research Agent (temp=0.0, strict JSON, NO <think> or stale tool traces)
                if "Pass 1 (Initial Research Analyst" in sys_text:
                    assert body["options"]["temperature"] == 0.0
                    # Must NEVER contain previous assistant <think> block or stale tool traces
                    assert "SECRET_PREVIOUS_THINK_BLOCK" not in user_text
                    assert "STALE_TOOL_TRACE_PAYLOAD" not in user_text
                    stage1_calls.append(body)
                    if len(stage1_calls) == 1:
                        # Attempt 1: returns status="missing" with a retry_query
                        payload_json = json.dumps(
                            {
                                "status": "missing",
                                "finding": "WidgetPro X2 has a 5200mAh battery.",
                                "correction": (
                                    "Prior turn claimed 4000mAh; official spec is 5200mAh."
                                ),
                                "source_ids": ["1"],
                                "retry_query": "WidgetPro X2 fast charging wattage 2026",
                            }
                        )
                    else:
                        # Attempt 2 (after 1 retry): tries to say "missing" AGAIN -> harness MUST
                        # enforce at most 1 retry and force a clean stop!
                        payload_json = json.dumps(
                            {
                                "status": "missing",
                                "finding": (
                                    "WidgetPro X2 has a 5200mAh battery and 65W USB-C charging."
                                ),
                                "correction": (
                                    "Prior turn claimed 4000mAh; official spec is 5200mAh."
                                ),
                                "source_ids": ["1", "3"],
                                "retry_query": "another retry that must be blocked",
                            }
                        )
                    return httpx.Response(
                        200,
                        stream=_Stream(
                            [
                                {
                                    "model": body["model"],
                                    "message": {"role": "assistant", "content": payload_json},
                                    "done": False,
                                },
                                {
                                    "model": body["model"],
                                    "message": {"role": "assistant", "content": ""},
                                    "done": True,
                                },
                            ]
                        ),
                    )

                # 3. Pass 2 Fact-Checker: no extra queries so winning IDs stay ["1", "3"]
                if "Pass 2 (Independent Fact-Checker" in sys_text:
                    return httpx.Response(
                        200,
                        stream=_Stream(
                            [
                                {
                                    "model": body["model"],
                                    "message": {
                                        "role": "assistant",
                                        "content": json.dumps(
                                            {
                                                "fact_checks": [
                                                    "Confirmed 5200mAh battery and 65W charging."
                                                ],
                                                "missing_angles": [],
                                                "verify_queries": [],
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
                        ),
                    )

                # 4. Final Answer Synthesis
                final_synth_payloads.append(body)
                return httpx.Response(
                    200,
                    stream=_Stream(
                        [
                            {
                                "model": body["model"],
                                "message": {
                                    "role": "assistant",
                                    "content": (
                                        "Correction: WidgetPro X2 actually packs a 5200mAh "
                                        "battery [1] with 65W USB-C fast charging [3]."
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
                    ),
                )
            return httpx.Response(404)

    class _WidgetWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                q = parse_qs(urlparse(url).query).get("q", [""])[0]
                seen_searx_queries.append(q)
                if "wattage" in q.lower() or "charging" in q.lower():
                    return httpx.Response(
                        200,
                        json={
                            "results": [
                                {
                                    "url": "https://charger.example.com/x2-power?utm_camp=1",
                                    "title": "WidgetPro X2 Charging Test",
                                    "content": "WidgetPro X2 supports 65W USB-C fast charging.",
                                }
                            ]
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://specs.example.com/widgetpro-x2?utm_source=s",
                                "title": "WidgetPro X2 Official Specs",
                                "content": "WidgetPro X2 official battery capacity is 5200mAh.",
                            },
                            {
                                "url": "https://noise.example.com/widgetpro-cases?sig=dropme",
                                "title": "WidgetPro X2 Silicone Cases",
                                "content": "DISTRACTOR_CASE_SNIPPET colorful rubber cases.",
                            },
                        ]
                    },
                )
            if "specs.example.com" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>WidgetPro X2 Official Specs</title></head>"
                        "<body><article><p>WidgetPro X2 official battery capacity is 5200mAh "
                        "across all 2026 retail units.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "noise.example.com" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>WidgetPro X2 Silicone Cases</title></head>"
                        "<body><article><p>DISTRACTOR_CASE_SNIPPET colorful silicone cases "
                        "for WidgetPro X2 in neon green and yellow.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "charger.example.com" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>WidgetPro X2 Charging Test</title></head>"
                        "<body><article><p>Lab measurements confirm WidgetPro X2 supports "
                        "65W USB-C Power Delivery fast charging.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404)

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(
            base_url="http://127.0.0.1:11434", transport=_StructuredAgentOllama()
        ),
    )
    mock_http = httpx.AsyncClient(transport=_WidgetWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "structured_stage1.db",
            knowledge_dir=tmp_path / "knowledge",
            proactive_grounding=True,
            enable_fast_orchestrator=False,
            enable_query_rewriter=True,
            enable_verification_pass=True,
        ),
        ollama_client=ollama,
        search_client=search_client,
        crawler=crawler,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        from core.schemas import TextPart, ThinkingPart, ToolResultPart

        conv = await app.state.repo.create_conversation(title="WidgetPro Check")
        # Seed a prior turn containing a <think> block, stale tool trace, and outdated 4000mAh claim
        u0 = await app.state.repo.add_message(
            conversation_id=conv.id,
            parent_id=None,
            role="user",
            parts=[TextPart(text="Tell me about WidgetPro X2")],
        )
        t0 = await app.state.repo.add_message(
            conversation_id=conv.id,
            parent_id=u0.id,
            role="tool",
            parts=[ToolResultPart(call_id="old1", ok=True, content="STALE_TOOL_TRACE_PAYLOAD")],
        )
        await app.state.repo.add_message(
            conversation_id=conv.id,
            parent_id=t0.id,
            role="assistant",
            parts=[
                ThinkingPart(text="SECRET_PREVIOUS_THINK_BLOCK"),
                TextPart(text="WidgetPro X2 has a 4000mAh battery."),
            ],
        )

        resp = await client.post(
            f"/api/conversations/{conv.id}/messages",
            json={
                "text": "/search Can you compare the current WidgetPro X2 battery and charging?",
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # 1. Stage 1 ran initial pass + AT MOST 1 retry (blocked 2nd retry cleanly!)
        assert len(stage1_calls) == 2
        assert all("another retry that must be blocked" not in q for q in seen_searx_queries)

        # 2. Final synthesis prompt checks (Fixes 1, 5, 6)
        assert len(final_synth_payloads) == 1
        synth_sys = final_synth_payloads[0]["messages"][0]["content"]
        synth_user = final_synth_payloads[0]["messages"][-1]["content"]

        # Grounding + recency precedence instructions present
        assert "<evidence>" in synth_sys
        assert "~" in synth_sys
        assert "contradicts earlier chat history" in synth_sys.lower()

        # <evidence> block sits at the VERY END right before generation!
        assert synth_user.rstrip().endswith("</evidence>")
        ev_start = synth_user.index("<evidence>")
        assert "Pass 1 Initial Findings" in synth_user[:ev_start]
        assert "Prior turn claimed 4000mAh; official spec is 5200mAh." in synth_user[:ev_start]

        # ONLY winning source_ids ["1", "3"] appear in <evidence>; distractor source [2] excluded!
        ev_block = synth_user[ev_start:]
        assert "[1] WidgetPro X2 Official Specs" in ev_block
        assert "[3] WidgetPro X2 Charging Test" in ev_block
        assert "DISTRACTOR_CASE_SNIPPET" not in ev_block
        # Raw tracking URLs never leak into prompt
        assert "utm_source=" not in synth_user
        assert "utm_camp=" not in synth_user

        # Emitted citations carry canonical IDs ("1", "2", "3") and stripped clean URLs
        cit_events = [d for n, d in events if n == "citation"]
        by_id = {c["id"]: c["source"] for c in cit_events}
        assert by_id["1"] == "https://specs.example.com/widgetpro-x2"
        assert by_id["3"] == "https://charger.example.com/x2-power"

    await mock_http.aclose()
    await ollama.aclose()


@pytest.mark.asyncio
async def test_research_agent_skips_web_search_when_reasoning_needs_no_search(
    tmp_path: Path,
) -> None:
    """When the Research Agent reasons no web search is needed, zero auto-searches run."""
    searx_hits: list[str] = []

    class _ReasoningNoSearchOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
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
                # Confirm Research Agent has native tool calling capabilities attached!
                tool_names = {t["function"]["name"] for t in (body.get("tools") or [])}
                assert {"web_search", "fetch_url"} <= tool_names
                return httpx.Response(
                    200,
                    stream=_Stream(
                        [
                            {
                                "model": body["model"],
                                "message": {
                                    "role": "assistant",
                                    "thinking": (
                                        "This is a standard computer science concept; "
                                        "no live web search is needed."
                                    ),
                                    "content": (
                                        "A B-tree keeps keys sorted in balanced multi-way nodes "
                                        "so disk reads stay O(log n)."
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
                    ),
                )
            return httpx.Response(404)

    class _FailIfSearchedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            searx_hits.append(str(request.url))
            return httpx.Response(500, text="Should not have searched!")

    fake_ollama = _ReasoningNoSearchOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_FailIfSearchedTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "no_auto_search.db",
            knowledge_dir=tmp_path / "knowledge",
        ),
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
                "text": "How does a B-tree compare to a hash table for range queries?",
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # ZERO auto-executed web searches; only 1 LLM call; clean visible answer!
        assert searx_hits == []
        assert not any(n == "tool.call" for n, _ in events)
        stage_text = "".join(d.get("text", "") for n, d in events if n == "agent.stage")
        assert "Auto-executing grounded web_search" not in stage_text
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "B-tree" in visible
        assert len(fake_ollama.payloads) == 1

    await mock_http.aclose()
    await ollama.aclose()


@pytest.mark.asyncio
async def test_research_agent_reasons_and_calls_web_search_then_fetch_url_with_own_queries(
    tmp_path: Path,
) -> None:
    """Research Agent autonomously invokes web_search & fetch_url with its own authored queries."""
    seen_queries: list[str] = []

    class _MultiStepToolCallingOllama(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            path = request.url.path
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
                    # Step 1: Research Agent reasons it needs live pricing and crafts its own query
                    return httpx.Response(
                        200,
                        stream=_Stream(
                            [
                                {
                                    "model": body["model"],
                                    "message": {
                                        "role": "assistant",
                                        "thinking": (
                                            "User asks about 2026 pricing; I should search "
                                            "for exact official pricing."
                                        ),
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "call_agent_ws_1",
                                                "function": {
                                                    "name": "web_search",
                                                    "arguments": {
                                                        "query": "NovaPad Pro 2026 official price"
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
                        ),
                    )
                if len(self.payloads) == 2:
                    # Step 2: Research Agent uses fetch_url to inspect the official spec page
                    return httpx.Response(
                        200,
                        stream=_Stream(
                            [
                                {
                                    "model": body["model"],
                                    "message": {
                                        "role": "assistant",
                                        "thinking": "Let me fetch the official specs page too.",
                                        "content": "",
                                        "tool_calls": [
                                            {
                                                "id": "call_agent_fu_2",
                                                "function": {
                                                    "name": "fetch_url",
                                                    "arguments": {
                                                        "url": "https://novapad.example.com/specs",
                                                        "question": "NovaPad Pro weight and screen",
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
                        ),
                    )
                # Step 3: Research Agent synthesizes grounded answer with canonical IDs [1] and [2]
                return httpx.Response(
                    200,
                    stream=_Stream(
                        [
                            {
                                "model": body["model"],
                                "message": {
                                    "role": "assistant",
                                    "thinking": "All facts verified; ready to answer.",
                                    "content": (
                                        "The NovaPad Pro starts at $799 [1] and weighs 440g "
                                        "with an 11-inch OLED display [2]."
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
                    ),
                )
            return httpx.Response(404)

    class _NovaWebTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "searxng.test/search" in url:
                q = parse_qs(urlparse(url).query).get("q", [""])[0]
                seen_queries.append(q)
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "url": "https://novapad.example.com/pricing",
                                "title": "NovaPad Pro Pricing 2026",
                                "content": "NovaPad Pro starts at $799 for the 256GB model.",
                            },
                            {
                                "url": "https://reviews.example.com/novapad-pro",
                                "title": "NovaPad Pro Review",
                                "content": "Official retail price is $799 across regions.",
                            },
                        ]
                    },
                )
            if "novapad.example.com/pricing" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>NovaPad Pro Pricing 2026</title></head>"
                        "<body><article><p>NovaPad Pro officially launches at $799 "
                        "for the base 256GB Wi-Fi model in 2026.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "reviews.example.com/novapad-pro" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>NovaPad Pro Review</title></head>"
                        "<body><article><p>At $799, the NovaPad Pro undercuts rivals "
                        "while keeping full OLED brightness.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            if "novapad.example.com/specs" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<html><head><title>NovaPad Pro Technical Specs</title></head>"
                        "<body><article><p>NovaPad Pro weighs 440g and features an "
                        "11-inch 120Hz OLED display.</p></article></body></html>"
                    ),
                    headers={"content-type": "text/html"},
                )
            return httpx.Response(404)

    fake_ollama = _MultiStepToolCallingOllama()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=fake_ollama),
    )
    mock_http = httpx.AsyncClient(transport=_NovaWebTransport())
    search_client = WebSearchClient(
        searxng_url="http://searxng.test/search?format=json&q=<query>",
        http_client=mock_http,
    )
    crawler = WebCrawler(http_client=mock_http, skip_ssrf_check=True, enable_browser_render=False)

    app = create_app(
        settings=Settings(
            db_path=tmp_path / "agent_tool_calling.db",
            knowledge_dir=tmp_path / "knowledge",
        ),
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
                    "Hey could you check what the current price and weight of the NovaPad Pro "
                    "is supposed to be this year?"
                ),
                "model": "qwen3.5:4b",
            },
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # SearXNG received ONLY the Research Agent's own authored query (no raw/truncated prompt!)
        assert seen_queries == ["NovaPad Pro 2026 official price"]
        called_names = [d["name"] for n, d in events if n == "tool.call"]
        assert called_names == ["web_search", "fetch_url"]
        visible = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "$799" in visible
        assert "440g" in visible

    await mock_http.aclose()
    await ollama.aclose()
