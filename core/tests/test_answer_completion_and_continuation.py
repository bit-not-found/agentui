"""Tests for answer completion detection, seam stitching, thinking guardrail, & continuation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from core.agent.completion import (
    compute_continuation_delta,
    detect_incomplete_answer,
)
from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_evt = "message"
    for line in body.splitlines():
        if line.startswith("event:"):
            cur_evt = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((cur_evt, json.loads(line.split(":", 1)[1].strip())))
    return events


def test_detect_incomplete_answer_catches_real_truncation_cases() -> None:
    # Exact failure pattern reported by user (ended at unclosed `**Use Case`)
    user_example = (
        "1. Core Difference: Local vs. Cloud\n"
        "Local (Offline/On-Premise):\n"
        "Control: High (you own the data).\n"
        "Latency: High (slower response times).\n"
        "**Use Case"
    )
    chk = detect_incomplete_answer(user_example, done_reason="stop")
    assert chk.incomplete is True
    assert chk.reason == "unclosed_bold_marker"
    assert chk.mode == "continue_partial"

    # Explicit Ollama `done_reason == "length"`
    chk_len = detect_incomplete_answer("Section 1 is complete.", done_reason="length")
    assert chk_len.incomplete is True
    assert chk_len.reason == "hit_token_limit"
    assert chk_len.mode == "continue_partial"

    # Exhausted entire token budget inside `<think>` with 0 visible chars
    chk_think = detect_incomplete_answer(
        "",
        thinking="1. Intro\n2. Local AI\n3. Cloud AI\n4. Recommendation",
        done_reason="length",
    )
    assert chk_think.incomplete is True
    assert chk_think.mode == "draft_from_thinking"
    assert len(chk_think.planned_sections) == 4

    # Unclosed code fence
    chk_code = detect_incomplete_answer("Here is the script:\n```python\ndef run():\n    pass")
    assert chk_code.incomplete is True
    assert chk_code.reason == "unclosed_code_fence"

    # Planned 4 sections in thinking, stopped cleanly after section 1
    chk_plan = detect_incomplete_answer(
        "1. Introduction\nThis section introduces the topic thoroughly and explains why it "
        "matters for local developers building autonomous agents in Python today.",
        thinking="Plan:\n1. Introduction\n2. Local AI\n3. Cloud AI\n4. Recommendation",
        done_reason="stop",
    )
    assert chk_plan.incomplete is True
    assert chk_plan.reason == "unfinished_numbered_plan"

    # Complete natural answer is NOT spuriously flagged
    chk_ok = detect_incomplete_answer(
        "Local AI runs privately on your machine via Ollama with zero API cost, whereas Cloud AI "
        "offers larger hosted models at the trade-off of network latency and per-token billing.",
        done_reason="stop",
    )
    assert chk_ok.incomplete is False


def test_compute_continuation_delta_deduplicates_seam_overlap() -> None:
    existing = "Latency: High.\n**Use Case"
    # Model echoes `**Use Case` when resuming -> zero duplication!
    delta = compute_continuation_delta(existing, "**Use Case:** Ideal for privacy-first agents.")
    assert delta == ":** Ideal for privacy-first agents."
    assert existing + delta == "Latency: High.\n**Use Case:** Ideal for privacy-first agents."

    # Model adds a polite preamble + echoed heading after newline
    delta2 = compute_continuation_delta(
        existing,
        "Sure, continuing from where I left off:\n\n**Use Case:** Local dev.",
    )
    assert delta2 == ":** Local dev."


async def test_e2e_seamless_auto_continuation_completes_truncated_answer(tmp_path: Path) -> None:
    """When Ollama stops with `done_reason='length'` mid-bold, harness auto-continues seamlessly."""
    calls: list[dict[str, Any]] = []

    class _TruncatingOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "4B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                calls.append(body)
                if len(calls) == 1:
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "thinking": "1. Local AI\n2. Cloud AI\n3. Verdict",
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": "1. Local AI\nControl: High.\n**Use Case",
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "length",
                        },
                    ]
                else:
                    # Continuation echoes `**Use Case` and completes sections 2 & 3!
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "**Use Case:** Offline agents.\n\n"
                                    "2. Cloud AI\nFast hosted scale.\n\n"
                                    "3. Verdict\nUse Local AI for privacy."
                                ),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "stop",
                        },
                    ]
                ndjson = "\n".join(json.dumps(c) for c in chunks) + "\n"
                return httpx.Response(200, content=ndjson.encode("utf-8"))
            return httpx.Response(404)

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=_TruncatingOllama()),
    )
    app = create_app(
        settings=Settings(
            db_path=tmp_path / "cont.db",
            default_model="qwen3.5:4b",
            max_auto_continuations=2,
            auto_unload_previous_model=False,
            cooperative_ram_shedding=False,
        ),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Compare Local AI vs Cloud AI for my local agent project."},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        # Continuation happened automatically with think=False and tools=None!
        assert len(calls) == 2
        assert calls[1].get("think") is False
        assert "tools" not in calls[1]

        streamed = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "**Use Case:** Offline agents." in streamed
        assert "**Use Case**Use Case" not in streamed
        assert "3. Verdict" in streamed
        assert "Use Local AI for privacy." in streamed

        # Persisted assistant message matches the full seamlessly stitched text
        detail = (await client.get(f"/api/conversations/{conv_id}")).json()
        asst_msgs = [m for m in detail["messages"] if m["role"] == "assistant"]
        assert len(asst_msgs) == 1
        saved_text = "".join(p["text"] for p in asst_msgs[0]["parts"] if p["type"] == "text")
        assert saved_text == streamed


async def test_e2e_thinking_budget_guardrail_hands_off_to_visible_answer(tmp_path: Path) -> None:
    """When runaway `<think>` hits `max_thinking_chars`, harness drafts the visible answer."""
    calls: list[dict[str, Any]] = []

    class _RunawayThinkingOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "thinking"],
                        "thinking": {"values": [True, False], "default": True},
                        "details": {"parameter_size": "4B"},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                calls.append(body)
                if len(calls) == 1:
                    # Emit >200 chars of thinking with zero visible content (exceeds test cap=120)
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "thinking": "1. Intro\n2. Details\n3. Conclusion\n" + ("x" * 160),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": "", "thinking": "more"},
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "stop",
                        },
                    ]
                else:
                    chunks = [
                        {
                            "model": body["model"],
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "1. Intro\nClear overview.\n\n"
                                    "2. Details\nComplete details.\n\n"
                                    "3. Conclusion\nDone."
                                ),
                            },
                            "done": False,
                        },
                        {
                            "model": body["model"],
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "stop",
                        },
                    ]
                ndjson = "\n".join(json.dumps(c) for c in chunks) + "\n"
                return httpx.Response(200, content=ndjson.encode("utf-8"))
            return httpx.Response(404)

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(
            base_url="http://127.0.0.1:11434",
            transport=_RunawayThinkingOllama(),
        ),
    )
    app = create_app(
        settings=Settings(
            db_path=tmp_path / "think_guard.db",
            default_model="qwen3.5:4b",
            max_thinking_chars=120,
            max_auto_continuations=2,
            auto_unload_previous_model=False,
            cooperative_ram_shedding=False,
        ),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        resp = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Write a short guide to local AI agents."},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)

        assert len(calls) == 2
        assert calls[1].get("think") is False
        streamed = "".join(d["text"] for n, d in events if n == "message.delta")
        assert "1. Intro" in streamed
        assert "3. Conclusion" in streamed


async def test_small_non_thinking_model_gets_clean_unpolluted_prompts(tmp_path: Path) -> None:
    """llama3.2:1b gets clean prompts on creative/guide turns without unrelated memory pollution."""
    chat_payloads: list[dict[str, Any]] = []

    class _Llama1BOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools"],
                        "thinking": {"values": [False], "default": False},
                        "details": {"parameter_size": "1.2B"},
                        "model_info": {"llama.context_length": 131072},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                chat_payloads.append(body)
                line = json.dumps(
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": "Clean on-topic response."},
                        "done": True,
                        "done_reason": "stop",
                    }
                )
                return httpx.Response(200, content=(line + "\n").encode("utf-8"))
            return httpx.Response(404)

    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=_Llama1BOllama()),
    )
    app = create_app(
        settings=Settings(
            db_path=tmp_path / "llama1b.db",
            default_model="llama3.2:1b",
            auto_unload_previous_model=False,
            cooperative_ram_shedding=False,
        ),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Seed unrelated noisy harness/project facts into long-term memory
        await client.post(
            "/api/memory",
            json={
                "kind": "fact",
                "title": "User Environment",
                "content": "I am using the harness right now on my ThinkPad T480.",
            },
        )

        # 1. Creative writing prompt -> ZERO memory pollution, ZERO agentic jargon, NO think/tools
        c1 = (await client.post("/api/conversations", json={})).json()["id"]
        kb_prompt = (
            "Write a 120-to-150-word product description for a mechanical keyboard designed "
            "specifically for night-owl programmers. End with a single short tagline."
        )
        r1 = await client.post(
            f"/api/conversations/{c1}/messages",
            json={"text": kb_prompt, "model": "llama3.2:1b"},
        )
        assert r1.status_code == 200
        p1 = chat_payloads[-1]
        assert "think" not in p1
        assert "tools" not in p1
        sys1 = p1["messages"][0]["content"]
        usr1 = p1["messages"][-1]["content"]
        assert "SuperQwen" not in sys1
        assert "MEMORILLA" not in sys1
        assert "Media Curator" not in sys1
        assert usr1 == kb_prompt
        assert "harness" not in usr1.lower()
        assert "memorilla" not in usr1.lower()

        # 2. General "where should I start" guide -> also 100% pure & unpolluted
        c2 = (await client.post("/api/conversations", json={})).json()["id"]
        guide_prompt = "Where should I start looking for getting into local Ai development"
        r2 = await client.post(
            f"/api/conversations/{c2}/messages",
            json={"text": guide_prompt, "model": "llama3.2:1b"},
        )
        assert r2.status_code == 200
        p2 = chat_payloads[-1]
        assert p2["messages"][-1]["content"] == guide_prompt
        assert "tools" not in p2

        # 3. Personal question ("my laptop") -> DOES recall the relevant personal fact!
        c3 = (await client.post("/api/conversations", json={})).json()["id"]
        r3 = await client.post(
            f"/api/conversations/{c3}/messages",
            json={"text": "What is my laptop setup?", "model": "llama3.2:1b"},
        )
        assert r3.status_code == 200
        p3 = chat_payloads[-1]
        combined3 = "\n".join(str(m.get("content") or "") for m in p3["messages"])
        assert "ThinkPad T480" in combined3

        # 4. Web UI CSS hides .thinking-wrap[hidden] so non-thinking models never show phantom UI
        html = (await client.get("/")).text
        assert ".thinking-wrap[hidden]" in html
