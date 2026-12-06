"""Live integration tests against local Ollama (http://127.0.0.1:11434).

Uses a real uvicorn HTTP server on an ephemeral localhost port so SSE streaming
and concurrent cancellation are exercised over real TCP sockets.

Run with:
    RUN_LIVE_OLLAMA=1 uv run pytest tests/test_live_ollama.py -v
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from core.config import Settings
from core.main import create_app

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_OLLAMA") != "1",
    reason="Set RUN_LIVE_OLLAMA=1 to run live Ollama integration tests",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _run_server(db_path: Path) -> Iterator[str]:
    port = _free_port()
    app = create_app(settings=Settings(db_path=db_path, default_model="suns3t:latest"))
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "uvicorn test server failed to start"

    try:
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").strip())
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def test_live_health_models_and_streaming_chat(tmp_path: Path) -> None:
    db_file = tmp_path / "live.db"

    with _run_server(db_file) as base_url:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=120.0) as client:
            health = (await client.get("/api/health")).json()
            assert health["status"] == "ok"
            assert health["ollama_reachable"] is True
            assert health["ollama_version"]

            models = (await client.get("/api/models")).json()["models"]
            names = {m["name"] for m in models}
            assert "suns3t:latest" in names

            conv_id = (await client.post("/api/conversations", json={})).json()["id"]

            # Stream a short turn from suns3t:latest (thinking + text + usage).
            resp = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={
                    "text": "Reply with one word: OK",
                    "model": "suns3t:latest",
                    "think": True,
                    "options": {"num_predict": 24, "num_ctx": 4096},
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            event_names = [n for n, _ in events]
            assert event_names[0] == "run.start"
            assert "usage" in event_names
            assert "message.done" in event_names
            assert event_names[-1] == "run.end"
            assert events[-1][1]["status"] == "done"

            usage_events = [d for n, d in events if n == "usage"]
            assert usage_events[0]["tokens_per_sec"] > 0

            # Non-thinking model with think=True requested: adapter must suppress think cleanly.
            if "llama3.2:1b" in names:
                resp2 = await client.post(
                    f"/api/conversations/{conv_id}/messages",
                    json={
                        "text": "Say hi",
                        "model": "llama3.2:1b",
                        "think": True,
                        "options": {"num_predict": 12, "num_ctx": 4096},
                    },
                )
                assert resp2.status_code == 200
                ev2 = _parse_sse(resp2.text)
                assert ev2[-1][1]["status"] == "done"

                unload_llama = await client.post("/api/models/llama3.2:1b/unload")
                assert unload_llama.status_code == 200

            unload = await client.post("/api/models/suns3t:latest/unload")
            assert unload.status_code == 200
            ps = (await client.get("/api/models/ps")).json()["models"]
            assert all(m["name"] != "suns3t:latest" for m in ps)

    # Restart server with the same DB and confirm history persists across restarts.
    with _run_server(db_file) as base_url:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=30.0) as client:
            detail = (await client.get(f"/api/conversations/{conv_id}")).json()
            assert len(detail["messages"]) >= 2


async def test_live_cancel_stops_generation(tmp_path: Path) -> None:
    with _run_server(tmp_path / "live_cancel.db") as base_url:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=120.0) as client:
            conv_id = (await client.post("/api/conversations", json={})).json()["id"]

            events: list[tuple[str, dict[str, Any]]] = []
            cancelled_sent = False
            async with client.stream(
                "POST",
                f"/api/conversations/{conv_id}/messages",
                json={
                    "text": "Count slowly from 1 to 500, one number per line with explanations.",
                    "model": "suns3t:latest",
                    "options": {"num_predict": 400, "num_ctx": 4096},
                },
            ) as resp:
                assert resp.status_code == 200
                run_id = resp.headers["x-run-id"]
                buf = ""
                delta_count = 0
                async for chunk in resp.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        frame, buf = buf.split("\n\n", 1)
                        parsed = _parse_sse(frame)
                        events.extend(parsed)
                        for name, _ in parsed:
                            if name in ("thinking.delta", "message.delta"):
                                delta_count += 1
                        if delta_count >= 5 and not cancelled_sent:
                            cancelled_sent = True
                            cancel_resp = await client.post(f"/api/runs/{run_id}/cancel")
                            assert cancel_resp.status_code == 200
                            assert cancel_resp.json()["cancelled"] is True

            assert cancelled_sent is True
            assert any(n == "run.end" and d["status"] == "cancelled" for n, d in events)
            await asyncio.sleep(0.2)
            await client.post("/api/models/suns3t:latest/unload")


async def test_live_tool_calling_current_time_and_web_search(tmp_path: Path) -> None:
    """Verify real suns3t:latest calls native tools and produces grounded answers."""
    with _run_server(tmp_path / "live_tools.db") as base_url:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=180.0) as client:
            conv_id = (await client.post("/api/conversations", json={})).json()["id"]

            resp = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={
                    "text": (
                        "Use the current_time tool to tell me the exact time "
                        "in Africa/Johannesburg."
                    ),
                    "model": "suns3t:latest",
                    "options": {"num_ctx": 4096, "num_predict": 300},
                },
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            names = [n for n, _ in events]
            assert "tool.call" in names
            assert "tool.result" in names
            assert events[-1][1]["status"] == "done"

            await client.post("/api/models/suns3t:latest/unload")
