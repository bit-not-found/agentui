"""Replay tests for FastAPI REST + SSE endpoints using a fake Ollama NDJSON server."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.config import Settings
from core.llm.ollama import OllamaClient
from core.main import create_app


class _ControlledNDJSONStream(httpx.AsyncByteStream):
    """Fake Ollama NDJSON stream that tracks upstream socket closure on cancel."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        delay_after_first: float = 0.0,
        on_first_chunk: asyncio.Event | None = None,
        on_closed: asyncio.Event | None = None,
    ) -> None:
        self._chunks = chunks
        self._delay_after_first = delay_after_first
        self._on_first_chunk = on_first_chunk
        self._on_closed = on_closed

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            yield (json.dumps(chunk) + "\n").encode("utf-8")
            if idx == 0:
                if self._on_first_chunk is not None:
                    self._on_first_chunk.set()
                if self._delay_after_first > 0:
                    await asyncio.sleep(self._delay_after_first)

    async def aclose(self) -> None:
        if self._on_closed is not None:
            self._on_closed.set()


class FakeOllamaTransport(httpx.AsyncBaseTransport):
    """Deterministic in-memory mock of Ollama 0.40.7 endpoints."""

    def __init__(self, *, slow_chat: bool = False, unreachable: bool = False) -> None:
        self.slow_chat = slow_chat
        self.unreachable = unreachable
        self.first_chunk_sent = asyncio.Event()
        self.stream_closed = asyncio.Event()
        self.last_chat_payload: dict[str, Any] | None = None
        self.deleted_models: list[str] = []
        self.unloaded_models: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if self.unreachable:
            raise httpx.ConnectError("Connection refused", request=request)

        path = request.url.path
        method = request.method

        if method == "GET" and path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.7"})

        if method == "GET" and path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "suns3t:latest",
                            "model": "suns3t:latest",
                            "size": 1107410989,
                            "digest": "sha256-suns3t",
                            "modified_at": "2026-12-04T12:42:19+02:00",
                            "details": {
                                "family": "qwen3",
                                "parameter_size": "1.72B",
                                "quantization_level": "Q4_K_M",
                                "context_length": 40960,
                            },
                            "capabilities": ["completion", "tools", "thinking"],
                        },
                        {
                            "name": "hf.co/bartowski/mlabonne_Qwen3-1.7B-abliterated-GGUF:Q4_K_M",
                            "model": "hf.co/bartowski/mlabonne_Qwen3-1.7B-abliterated-GGUF:Q4_K_M",
                            "size": 1107410989,
                            "digest": "sha256-suns3t",
                            "details": {
                                "family": "qwen3",
                                "parameter_size": "1.72B",
                                "quantization_level": "Q4_K_M",
                                "context_length": 40960,
                            },
                            "capabilities": ["completion", "tools", "thinking"],
                        },
                        {
                            "name": "llama3.2:1b",
                            "model": "llama3.2:1b",
                            "size": 1321098329,
                            "digest": "sha256-llama",
                            "details": {
                                "family": "llama",
                                "parameter_size": "1.2B",
                                "quantization_level": "Q8_0",
                                "context_length": 131072,
                            },
                            "capabilities": ["completion", "tools"],
                        },
                    ]
                },
            )

        if method == "GET" and path == "/api/ps":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "suns3t:latest",
                            "model": "suns3t:latest",
                            "size": 1634761440,
                            "size_vram": 0,
                            "digest": "sha256-suns3t",
                            "context_length": 4096,
                            "runner": "llamacpp",
                            "expires_at": "2026-12-05T15:00:00+02:00",
                        }
                    ]
                },
            )

        if method == "POST" and path == "/api/show":
            body = json.loads(request.content.decode("utf-8"))
            model = body.get("model", "")
            if "llama" in model:
                return httpx.Response(
                    200,
                    json={
                        "thinking": {"values": [False], "default": False},
                        "capabilities": ["completion", "tools"],
                        "model_info": {"llama.context_length": 131072},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "thinking": {"values": [True], "default": True},
                    "capabilities": ["completion", "tools", "thinking"],
                    "model_info": {"qwen3.context_length": 40960},
                },
            )

        if method == "POST" and path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("keep_alive") == 0 and body.get("messages") == []:
                self.unloaded_models.append(body["model"])
                return httpx.Response(
                    200,
                    json={
                        "model": body["model"],
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": "unload",
                    },
                )

            self.last_chat_payload = body
            if self.slow_chat:
                chunks = [
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": "First "},
                        "done": False,
                    },
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": "Never reached"},
                        "done": True,
                        "eval_count": 2,
                        "eval_duration": 1_000_000_000,
                    },
                ]
                return httpx.Response(
                    200,
                    stream=_ControlledNDJSONStream(
                        chunks,
                        delay_after_first=10.0,
                        on_first_chunk=self.first_chunk_sent,
                        on_closed=self.stream_closed,
                    ),
                )

            chunks = [
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "", "thinking": "Step 1. "},
                    "done": False,
                },
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Hello "},
                    "done": False,
                },
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "from replay!"},
                    "done": False,
                },
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 10,
                    "eval_count": 15,
                    "eval_duration": 2_000_000_000,
                    "load_duration": 500_000_000,
                    "total_duration": 2_600_000_000,
                },
            ]
            return httpx.Response(
                200,
                stream=_ControlledNDJSONStream(chunks, on_closed=self.stream_closed),
            )

        if method == "POST" and path == "/api/pull":
            pull_chunks = [
                {"status": "pulling manifest"},
                {"status": "downloading", "digest": "sha256:abc", "total": 1000, "completed": 500},
                {"status": "downloading", "digest": "sha256:abc", "total": 1000, "completed": 1000},
                {"status": "success"},
            ]
            return httpx.Response(200, stream=_ControlledNDJSONStream(pull_chunks))

        if method == "DELETE" and path == "/api/delete":
            body = json.loads(request.content.decode("utf-8"))
            self.deleted_models.append(body["model"])
            return httpx.Response(200, json={})

        return httpx.Response(404, json={"error": f"Unhandled {method} {path}"})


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


async def test_c0_spike_and_health(tmp_path: Path) -> None:
    transport = FakeOllamaTransport()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    app = create_app(
        settings=Settings(db_path=tmp_path / "core.db"),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        spike = await client.get("/")
        assert spike.status_code == 200
        assert "Local Agent Core" in spike.text
        assert "Stop" in spike.text

        health = await client.get("/api/health")
        assert health.status_code == 200
        data = health.json()
        assert data["status"] == "ok"
        assert data["ollama_reachable"] is True
        assert data["ollama_version"] == "0.40.7"
    await ollama.aclose()


async def test_health_degraded_when_ollama_unreachable(tmp_path: Path) -> None:
    transport = FakeOllamaTransport(unreachable=True)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    app = create_app(settings=Settings(db_path=tmp_path / "degraded.db"), ollama_client=ollama)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        resp = await client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "degraded"
        assert resp.json()["ollama_reachable"] is False
    await ollama.aclose()


async def test_chat_sse_persistence_and_no_content_in_info_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_file = tmp_path / "chat.db"
    transport = FakeOllamaTransport()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    app = create_app(settings=Settings(db_path=db_file), ollama_client=ollama)

    secret_phrase = "SUPER_SECRET_USER_PROMPT_XYZ_999"

    with caplog.at_level(logging.INFO):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client,
        ):
            created = await client.post("/api/conversations", json={})
            assert created.status_code == 201
            conv_id = created.json()["id"]

            stream_resp = await client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": secret_phrase, "think": True},
            )
            assert stream_resp.status_code == 200
            assert stream_resp.headers["content-type"].startswith("text/event-stream")
            assert stream_resp.headers["x-run-id"].startswith("run_")

            events = _parse_sse(stream_resp.text)
            non_status_names = [name for name, _ in events if name != "tool.status"]
            assert non_status_names == [
                "run.start",
                "thinking.delta",
                "message.delta",
                "message.delta",
                "usage",
                "message.done",
                "run.end",
            ]
            usage_ev = next(data for name, data in events if name == "usage")
            assert usage_ev["tokens_per_sec"] == 7.5
            assert events[-1][1]["status"] == "done"

            # Verify conversation auto-titled and searchable.
            listed = await client.get("/api/conversations", params={"q": "replay"})
            assert listed.status_code == 200
            assert [c["id"] for c in listed.json()] == [conv_id]

            # Rename conversation.
            patched = await client.patch(
                f"/api/conversations/{conv_id}",
                json={"title": "Renamed Chat"},
            )
            assert patched.status_code == 200
            assert patched.json()["title"] == "Renamed Chat"

    # Security check: message content MUST NEVER appear in INFO logs.
    for record in caplog.records:
        if record.levelno >= logging.INFO:
            assert secret_phrase not in record.getMessage()
            assert "Hello from replay!" not in record.getMessage()

    # Restart app with same DB and confirm persistence across restarts.
    app2 = create_app(settings=Settings(db_path=db_file), ollama_client=ollama)
    async with (
        app2.router.lifespan_context(app2),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://test",
        ) as client,
    ):
        detail = await client.get(f"/api/conversations/{conv_id}")
        assert detail.status_code == 200
        body = detail.json()
        assert body["title"] == "Renamed Chat"
        assert len(body["messages"]) == 2
        assert body["messages"][0]["role"] == "user"
        assert body["messages"][0]["parts"] == [{"type": "text", "text": secret_phrase}]
        assert body["messages"][1]["role"] == "assistant"
        assert body["messages"][1]["parts"] == [
            {"type": "thinking", "text": "Step 1. "},
            {"type": "text", "text": "Hello from replay!"},
        ]
        assert body["messages"][1]["usage"]["tokens_per_sec"] == 7.5

        # Delete conversation.
        deleted = await client.delete(f"/api/conversations/{conv_id}")
        assert deleted.status_code == 204
        missing = await client.get(f"/api/conversations/{conv_id}")
        assert missing.status_code == 404

    await ollama.aclose()


async def test_cancel_closes_upstream_ollama_stream(tmp_path: Path) -> None:
    transport = FakeOllamaTransport(slow_chat=True)
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    app = create_app(settings=Settings(db_path=tmp_path / "cancel.db"), ollama_client=ollama)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]

        cancelled_run_id: str | None = None

        async def _cancel_when_streaming() -> None:
            nonlocal cancelled_run_id
            await asyncio.wait_for(transport.first_chunk_sent.wait(), timeout=2.0)
            # Wait briefly until run_manager registers the active run id.
            for _ in range(20):
                if app.state.run_manager._active_runs:
                    break
                await asyncio.sleep(0.01)
            cancelled_run_id = next(iter(app.state.run_manager._active_runs.keys()))
            cancel_resp = await client.post(f"/api/runs/{cancelled_run_id}/cancel")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["cancelled"] is True

        cancel_task = asyncio.create_task(_cancel_when_streaming())
        resp = await asyncio.wait_for(
            client.post(
                f"/api/conversations/{conv_id}/messages",
                json={"text": "Write a very long story"},
            ),
            timeout=3.0,
        )
        await cancel_task

        assert resp.status_code == 200
        collected = _parse_sse(resp.text)
        assert transport.stream_closed.is_set()
        assert any(name == "run.end" and data["status"] == "cancelled" for name, data in collected)
        assert cancelled_run_id is not None
        run_record = await app.state.repo.get_run(cancelled_run_id)
        assert run_record is not None
        assert run_record.status == "cancelled"

    await ollama.aclose()


async def test_models_api_list_ps_pull_unload_delete(tmp_path: Path) -> None:
    transport = FakeOllamaTransport()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    app = create_app(settings=Settings(db_path=tmp_path / "models.db"), ollama_client=ollama)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        listed = await client.get("/api/models")
        assert listed.status_code == 200
        models = {m["name"]: m for m in listed.json()["models"]}
        assert models["suns3t:latest"]["loaded"] is True
        assert models["suns3t:latest"]["supports_thinking"] is True
        assert models["suns3t:latest"]["context_length"] == 40960
        assert models["llama3.2:1b"]["loaded"] is False
        assert models["llama3.2:1b"]["supports_thinking"] is False

        ps = await client.get("/api/models/ps")
        assert ps.status_code == 200
        assert len(ps.json()["models"]) == 1

        pull = await client.post("/api/models/pull", json={"name": "qwen3:0.6b"})
        assert pull.status_code == 200
        pull_events = _parse_sse(pull.text)
        assert pull_events[0][0] == "pull.progress"
        assert any(e[1].get("percent") == 50.0 for e in pull_events)
        assert pull_events[-1] == ("pull.done", {"model": "qwen3:0.6b", "status": "success"})

        # Test model names containing slashes (Hugging Face refs).
        hf_model = "hf.co/bartowski/mlabonne_Qwen3-1.7B-abliterated-GGUF:Q4_K_M"
        unload = await client.post(f"/api/models/{hf_model}/unload")
        assert unload.status_code == 200
        assert unload.json()["status"] == "unload"
        assert transport.unloaded_models == [hf_model]

        deleted = await client.delete(f"/api/models/{hf_model}")
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "deleted"
        assert transport.deleted_models == [hf_model]

    await ollama.aclose()


async def test_optional_bearer_token_and_input_validation(tmp_path: Path) -> None:
    transport = FakeOllamaTransport()
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=transport),
    )
    app = create_app(
        settings=Settings(db_path=tmp_path / "auth.db", auth_token="top-secret"),
        ollama_client=ollama,
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        # /api/health stays accessible; protected endpoints require token.
        assert (await client.get("/api/health")).status_code == 200
        assert (await client.get("/api/conversations")).status_code == 401
        assert (
            await client.get(
                "/api/conversations",
                headers={"Authorization": "Bearer wrong"},
            )
        ).status_code == 403

        headers = {"Authorization": "Bearer top-secret"}
        conv_resp = await client.post("/api/conversations", json={}, headers=headers)
        assert conv_resp.status_code == 201
        conv_id = conv_resp.json()["id"]

        # Reject empty message or extra unexpected fields.
        bad = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "   "},
            headers=headers,
        )
        assert bad.status_code == 422

    await ollama.aclose()
