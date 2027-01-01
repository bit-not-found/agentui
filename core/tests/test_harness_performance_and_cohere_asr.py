"""Tests for Cohere Transcribe 2.0 Nano recovery and harness CPU/RAM/KV-cache optimizations."""

from __future__ import annotations

import io
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from core.agent.prompts import format_turn_memory_context
from core.agent.resources import build_model_runtime_profile, infer_parameter_size_b
from core.agent.router import route_user_turn
from core.asr.audio import normalize_audio_to_wav
from core.asr.backends import (
    CohereTranscribeBackend,
    _condition_audio_for_asr,
    _normalize_cohere_language,
    _TransformersHandle,
)
from core.asr.base import ASRBackend, ASRBackendType, ASRError, ASRModelSpec
from core.asr.catalog import default_builtin_models
from core.asr.service import ASRService
from core.config import Settings
from core.llm.adapter import ModelCapabilities
from core.llm.ollama import OllamaClient
from core.main import create_app
from core.tools.base import Tool, ToolResult, ToolSource


def _make_wav_bytes(samples: list[int], sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def test_cohere_language_normalization_and_quiet_mic_conditioning() -> None:
    assert _normalize_cohere_language("en") == "en"
    assert _normalize_cohere_language("eng") == "en"
    assert _normalize_cohere_language("en-US") == "en"
    assert _normalize_cohere_language("fra") == "fr"
    assert _normalize_cohere_language("auto") is None
    assert _normalize_cohere_language("swh") is None  # unsupported -> auto-detect

    # Quiet laptop mic waveform with DC offset gets cleaned and gently boosted
    t = np.linspace(0, 0.5, 8000, dtype=np.float32)
    quiet = 0.02 * np.sin(2 * np.pi * 440 * t) + 0.05  # DC offset + 0.02 peak
    conditioned, orig_peak = _condition_audio_for_asr(quiet)
    assert abs(orig_peak - 0.02) < 0.002
    assert abs(float(np.mean(conditioned))) < 0.001
    assert float(np.max(np.abs(conditioned))) > 0.20


def test_cohere_backend_pops_chunk_index_and_recovers_empty_clean_mode(tmp_path: Path) -> None:
    """When audible speech returns empty in `clean` mode, Cohere retries `verbatim` then auto."""
    spec = next(m for m in default_builtin_models() if m.id == "cohere-transcribe-2-nano")
    calls: list[dict[str, Any]] = []
    generate_saw_chunk_idx = False

    class _FakeBatch(dict):
        def to(self, *_args: Any, **_kwargs: Any) -> _FakeBatch:
            return self

    class _FakeProcessor:
        def apply_transcription_request(
            self,
            audio: Any,
            language: str | None = None,
            transcript_mode: str = "verbatim",
        ) -> _FakeBatch:
            del audio
            calls.append({"language": language, "transcript_mode": transcript_mode})
            return _FakeBatch(
                {
                    "input_features": [1.0],
                    "audio_chunk_index": [(0, None)],
                    "mode": transcript_mode,
                    "lang": language,
                }
            )

        def decode(
            self,
            outputs: Any,
            skip_special_tokens: bool = True,
            audio_chunk_index: Any = None,
        ) -> str:
            del skip_special_tokens, audio_chunk_index
            return str(outputs)

    class _FakeModel:
        def generate(self, **kwargs: Any) -> str:
            nonlocal generate_saw_chunk_idx
            if "audio_chunk_index" in kwargs:
                generate_saw_chunk_idx = True
            # Simulate `clean` + forced `en` returning empty, then `verbatim` + `en` returning text
            if kwargs.get("mode") == "clean":
                return ""
            return "Hello from verbatim fallback"

    n = 8000
    tone = [int(4000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(n)]
    wav_path = tmp_path / "speech.wav"
    wav_path.write_bytes(_make_wav_bytes(tone))

    backend = CohereTranscribeBackend()
    handle = _TransformersHandle(
        processor=_FakeProcessor(),
        model=_FakeModel(),
        device="cpu",
        dtype=None,
        compute_type="float32",
        language_map={},
    )
    text, det_lang = backend.transcribe(
        handle,
        wav_path,
        spec,
        language="eng",
        transcript_mode="clean",
    )
    assert generate_saw_chunk_idx is False
    assert text == "Hello from verbatim fallback"
    assert det_lang == "en"
    assert calls == [
        {"language": "en", "transcript_mode": "clean"},
        {"language": "en", "transcript_mode": "verbatim"},
    ]


async def test_asr_service_reports_silent_mic_explicitly(tmp_path: Path) -> None:
    """Pure digital silence returning empty transcript raises actionable `asr_silent_audio` 422."""

    class _EmptyBackend(ASRBackend):
        backend_type: ASRBackendType = "cohere_transcribe"

        def check_runtime(self) -> tuple[bool, str | None, str | None]:
            return True, None, None

        def load(self, spec: ASRModelSpec, **_kwargs: Any) -> dict[str, str]:
            return {"id": spec.id}

        def transcribe(self, *_args: Any, **_kwargs: Any) -> tuple[str, str | None]:
            return "", "en"

    silent_wav = _make_wav_bytes([0] * 8000)
    norm = normalize_audio_to_wav(silent_wav, filename="silent.wav")
    assert norm.is_silent is True
    norm.cleanup()

    svc = ASRService(
        default_model_id="cohere-transcribe-2-nano",
        preload_on_startup=False,
        models_path=tmp_path / "asr_models.json",
        state_path=tmp_path / "asr_state.json",
        backends={"cohere_transcribe": _EmptyBackend()},
    )
    try:
        with pytest.raises(ASRError) as exc:
            await svc.transcribe_bytes(silent_wav, filename="silent.wav")
        assert exc.value.code == "asr_silent_audio"
        assert exc.value.status_code == 422
    finally:
        await svc.close()


def test_model_runtime_profile_scales_for_bigger_models_and_tight_ram() -> None:
    cfg = Settings()

    small_caps = ModelCapabilities(parameter_size_b=1.72, context_length=40960)
    small_prof = build_model_runtime_profile(
        "suns3t:latest", small_caps, cfg, available_ram_mb=8000
    )
    assert small_prof.tier == "small"
    assert small_prof.first_token_timeout_seconds == 180.0
    assert small_prof.recommended_num_ctx == 4096
    assert small_prof.should_shed_voice_ram is False

    # Model-name size fallback when Ollama /api/show omits parameter_size_b
    unknown_caps = ModelCapabilities(parameter_size_b=None, context_length=32768)
    assert infer_parameter_size_b("qwen3:8b", unknown_caps) == 8.0
    assert infer_parameter_size_b("llama3.1:14b-instruct-q4_K_M", unknown_caps) == 14.0

    large_prof = build_model_runtime_profile("qwen3:8b", unknown_caps, cfg, available_ram_mb=4200)
    assert large_prof.tier == "large"
    assert large_prof.first_token_timeout_seconds >= 360.0
    assert large_prof.chunk_timeout_seconds >= 120.0
    assert large_prof.recommended_num_ctx == 3072
    assert large_prof.default_num_predict == 1792
    assert large_prof.should_shed_voice_ram is True

    # Thinking models get extra token headroom so thinking + visible answer don't collide
    think_caps = ModelCapabilities(
        parameter_size_b=8.0, context_length=32768, supports_thinking=True
    )
    think_prof = build_model_runtime_profile("qwen3:8b", think_caps, cfg, available_ram_mb=4200)
    assert think_prof.default_num_predict == 2560

    xl_prof = build_model_runtime_profile("qwen2.5:14b", unknown_caps, cfg, available_ram_mb=3800)
    assert xl_prof.tier == "xlarge"
    assert xl_prof.first_token_timeout_seconds >= 500.0
    assert xl_prof.recommended_num_ctx == 2048
    assert xl_prof.history_window_messages == 2

    # Short unit-test timeouts (< 30s) remain exact and unscaled
    test_cfg = Settings(llm_first_token_timeout_seconds=1.0, llm_chunk_timeout_seconds=1.0)
    test_prof = build_model_runtime_profile("qwen3:8b", unknown_caps, test_cfg)
    assert test_prof.first_token_timeout_seconds == 1.0
    assert test_prof.chunk_timeout_seconds == 1.0


def test_router_avoids_attaching_tools_on_general_conceptual_chat() -> None:
    async def _noop(_args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(ok=True, content="ok")

    tools = [
        Tool(
            id="native:web_search",
            name="web_search",
            description="Search web",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.NATIVE,
            handler=_noop,
        ),
        Tool(
            id="native:fetch_url",
            name="fetch_url",
            description="Fetch URL",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.NATIVE,
            handler=_noop,
        ),
        Tool(
            id="native:memory_search",
            name="memory_search",
            description="Search memory",
            parameters={"type": "object", "properties": {}},
            source=ToolSource.NATIVE,
            handler=_noop,
        ),
    ]

    # Conceptual / brainstorming prompts skip ~700 tokens of tool schemas
    r_direct = route_user_turn(
        "Help me design a clean Postgres schema for an e-commerce app", tools
    )
    assert r_direct.mode == "direct"
    assert r_direct.selected_tools == []

    # Live factual lookup still equips web_search + fetch_url (without unused memory_search)
    r_web = route_user_turn("What is the latest Python release version?", tools)
    assert r_web.mode == "tool_loop"
    tool_names = [t.name for t in r_web.selected_tools]
    assert "web_search" in tool_names
    assert "memory_search" not in tool_names


async def test_kv_prefix_stays_static_and_model_switch_unloads_previous_model(
    tmp_path: Path,
) -> None:
    """System prompt stays static across turns for KV cache hits & model switching frees RAM."""
    chat_payloads: list[dict[str, Any]] = []
    unloaded_models: list[str] = []

    class _MockOllama(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/show":
                body = json.loads(request.content.decode("utf-8"))
                m = body.get("model", "")
                size = "8B" if "8b" in m else "1.7B"
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion", "tools"],
                        "details": {"parameter_size": size},
                        "model_info": {"qwen3.context_length": 32768},
                    },
                )
            if request.url.path == "/api/chat":
                body = json.loads(request.content.decode("utf-8"))
                if body.get("keep_alive") == 0 and body.get("messages") == []:
                    unloaded_models.append(str(body.get("model")))
                    return httpx.Response(200, json={"done": True, "done_reason": "unload"})
                chat_payloads.append(body)
                line = json.dumps(
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": "Fast response."},
                        "done": True,
                    }
                )
                return httpx.Response(200, content=(line + "\n").encode("utf-8"))
            return httpx.Response(404)

    class _FakeVoiceService:
        def __init__(self, label: str) -> None:
            self.label = label
            self.shed_calls: list[float] = []

        async def start(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def unload_if_idle(self, *, min_idle_seconds: float = 30.0) -> list[str]:
            self.shed_calls.append(min_idle_seconds)
            return [self.label]

    fake_asr = _FakeVoiceService("cohere-transcribe-2-nano")
    fake_tts = _FakeVoiceService("africa-tts")
    ollama = OllamaClient(
        "http://127.0.0.1:11434",
        client=httpx.AsyncClient(base_url="http://127.0.0.1:11434", transport=_MockOllama()),
    )
    app = create_app(
        settings=Settings(
            db_path=tmp_path / "perf.db",
            default_model="small:1.7b",
            auto_unload_previous_model=True,
            cooperative_ram_shedding=True,
        ),
        ollama_client=ollama,
        asr_service=fake_asr,  # type: ignore[arg-type]
        tts_service=fake_tts,  # type: ignore[arg-type]
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        conv_id = (await client.post("/api/conversations", json={})).json()["id"]
        r1 = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Hi there!", "model": "small:1.7b"},
        )
        assert r1.status_code == 200
        # Switch to a bigger 8B model -> previous small:1.7b is unloaded and idle voice shed!
        r2 = await client.post(
            f"/api/conversations/{conv_id}/messages",
            json={"text": "Thanks!", "model": "qwen3:8b"},
        )
        assert r2.status_code == 200

    assert "small:1.7b" in unloaded_models
    assert len(fake_asr.shed_calls) >= 1
    assert len(fake_tts.shed_calls) >= 1
    # System prompt is 100% static across turns -> Ollama KV prefix cache hits!
    assert len(chat_payloads) == 2
    assert chat_payloads[0]["messages"][0]["content"] == chat_payloads[1]["messages"][0]["content"]
    # Bounded default num_predict prevents runaway CPU loops while keeping room for full answers
    assert chat_payloads[1]["options"]["num_predict"] == 1792
    assert format_turn_memory_context(memory_context="Fact: X") != ""
