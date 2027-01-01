"""Unit and API tests for modular local Text-to-Speech (AfriSpeech/africa-tts) and Web UI hooks."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import struct
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.config import Settings
from core.main import create_app
from core.tts.backends import (
    AfricaTTSBackend,
    _AfricaTTSHandle,
    audio_array_to_pcm16,
    pcm16_to_wav_bytes,
)
from core.tts.base import (
    CreateTTSModelRequest,
    TTSBackend,
    TTSBackendType,
    TTSError,
    TTSModelSpec,
    UpdateTTSConfigRequest,
)
from core.tts.service import TTSService
from core.tts.text_chunker import clean_text_for_speech, split_into_realtime_chunks


def _make_pcm_tone(duration_s: float = 0.2, sample_rate: int = 24000) -> bytes:
    n = int(duration_s * sample_rate)
    samples = [int(8000 * math.sin(2 * math.pi * 440 * i / sample_rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


class _FakeTTSBackend(TTSBackend):
    """Deterministic in-memory TTS backend for fast offline testing."""

    def __init__(self, backend_type: TTSBackendType) -> None:
        self.backend_type = backend_type
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.synth_calls: list[dict[str, Any]] = []

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        return True, None, None

    def load(
        self,
        spec: TTSModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
    ) -> dict[str, Any]:
        del device, cache_dir, hf_token, local_files_only, cpu_threads
        self.load_calls.append(spec.id)
        return {"spec_id": spec.id}

    def unload(self, handle: Any) -> None:
        self.unload_calls.append(str(handle.get("spec_id")))

    def synthesize_pcm(
        self,
        handle: Any,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int]:
        self.synth_calls.append(
            {
                "spec_id": spec.id,
                "text": text,
                "language": language,
                "voice_path": str(voice_path) if voice_path else None,
                "speed": speed,
                "handle": handle,
            }
        )
        return _make_pcm_tone(0.15, spec.sample_rate), spec.sample_rate


def _make_test_tts_service(
    tmp_path: Path,
) -> tuple[TTSService, dict[TTSBackendType, _FakeTTSBackend]]:
    backends: dict[TTSBackendType, _FakeTTSBackend] = {
        "africa_tts": _FakeTTSBackend("africa_tts"),
        "pocket_tts": _FakeTTSBackend("pocket_tts"),
        "espeak_instant": _FakeTTSBackend("espeak_instant"),
        "openai_compatible": _FakeTTSBackend("openai_compatible"),
    }
    svc = TTSService(
        default_model_id="africa-tts",
        device="cpu",
        preload_on_startup=False,
        max_loaded_models=1,
        models_path=tmp_path / "tts_models.json",
        state_path=tmp_path / "tts_state.json",
        voices_dir=tmp_path / "tts_voices",
        backends=backends,
    )
    return svc, backends


def test_text_chunker_cleans_markdown_and_splits_for_low_ttfa() -> None:
    raw = (
        "# Hello **Africa**\n\n"
        "Check [this link](https://example.com) and citation [1, 2].\n"
        "```python\nprint('ignore code')\n```\n"
        "First sentence is short! Second sentence explains how fast local streaming works "
        "across ninety-two African languages and English without waiting for the entire reply."
    )
    cleaned = clean_text_for_speech(raw)
    assert "```" not in cleaned
    assert "ignore code" not in cleaned
    assert "https://example.com" not in cleaned
    assert "[1, 2]" not in cleaned
    assert "Hello Africa." in cleaned
    assert "this link" in cleaned

    chunks = split_into_realtime_chunks(raw, first_chunk_max_chars=90, chunk_max_chars=140)
    assert len(chunks) >= 2
    assert len(chunks[0]) <= 95


def test_africa_tts_catalog_and_pcm_conversion(tmp_path: Path) -> None:
    svc, _ = _make_test_tts_service(tmp_path)
    state = svc.get_state()

    assert state.active_model_id == "africa-tts"
    by_id = {m.id: m for m in state.models}
    assert "africa-tts" in by_id
    assert "pocket-tts-18m" in by_id
    assert "espeak-instant" in by_id
    assert by_id["africa-tts"].repo_id == "AfriSpeech/africa-tts"
    assert by_id["pocket-tts-18m"].backend == "pocket_tts"
    assert by_id["espeak-instant"].backend == "espeak_instant"
    lang_codes = {opt.code for opt in by_id["africa-tts"].languages}
    assert {
        "en",
        "swh",
        "twi",
        "yor",
        "hau",
        "ibo",
        "zul",
        "xho",
        "lug",
        "amh",
        "sna",
    } <= lang_codes

    # Float32 sequence converts cleanly to 16-bit PCM WAV
    pcm = audio_array_to_pcm16([0.0, 0.5, -0.5, 1.0, -1.0])
    wav_data = pcm16_to_wav_bytes(pcm, sample_rate=24000)
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 5


def test_africa_tts_backend_language_alias_and_voice_cloning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeEngine:
        sample_rate = 24000

        def generate(self, text: str, lang: str = "twi", voice: str | None = None) -> list[float]:
            calls.append({"text": text, "lang": lang, "voice": voice})
            if lang != "swh":
                raise ValueError("Use ISO-639-3 code swh")
            return [0.1, -0.1, 0.2, -0.2]

    svc, _ = _make_test_tts_service(tmp_path)
    spec = svc._get_spec("africa-tts")
    backend = AfricaTTSBackend()
    handle = _AfricaTTSHandle(engine=_FakeEngine(), device="cpu", sample_rate=24000)

    # Swahili 'sw' resolves cleanly to 'swh' and passes voice clone path
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(pcm16_to_wav_bytes(_make_pcm_tone(0.2, 16000), 16000))
    pcm, sr = backend.synthesize_pcm(handle, "Habari!", spec, language="sw", voice_path=ref_wav)
    assert sr == 24000
    assert len(pcm) == 8
    assert calls[-1]["lang"] == "swh"
    assert calls[-1]["voice"] == str(ref_wav)

    # English without espeak-ng returns clear 503 guidance instead of raw 500
    monkeypatch.setattr("core.tts.backends.espeak_is_available", lambda: False)
    with pytest.raises(TTSError) as exc:
        backend.synthesize_pcm(handle, "Hello", spec, language="en")
    assert exc.value.code == "tts_espeak_missing"
    assert exc.value.status_code == 503


async def test_tts_api_synthesize_stream_ps_voices_and_openai_compat(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    svc, backends = _make_test_tts_service(tmp_path)
    cfg = Settings(
        db_path=tmp_path / "tts_test.db",
        tts_models_path=tmp_path / "tts_models.json",
        tts_state_path=tmp_path / "tts_state.json",
        tts_voices_dir=tmp_path / "tts_voices",
    )
    app = create_app(settings=cfg, tts_service=svc, register_default_tools=False)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. GET /api/tts/models
            r = await client.get("/api/tts/models")
            assert r.status_code == 200
            data = r.json()
            assert data["active_model_id"] == "africa-tts"
            assert len(data["models"]) >= 3

            # 2. Upload reference voice clip for cloning
            ref_wav = pcm16_to_wav_bytes(_make_pcm_tone(0.3, 16000), sample_rate=16000)
            v_resp = await client.post(
                "/api/tts/voices",
                files={"file": ("kofi.wav", ref_wav, "audio/wav")},
                data={"name": "Kofi"},
            )
            assert v_resp.status_code == 201
            voice_id = v_resp.json()["id"]

            # 3. Update config (language=twi, auto_read=True, voice_id, speed=1.15)
            cfg_resp = await client.patch(
                "/api/tts/config",
                json={
                    "active_model_id": "africa-tts",
                    "language": "twi",
                    "voice_id": voice_id,
                    "speed": 1.15,
                    "auto_read": True,
                },
            )
            assert cfg_resp.status_code == 200
            cfg_data = cfg_resp.json()
            assert cfg_data["active_model_id"] == "africa-tts"
            assert cfg_data["auto_read"] is True
            assert cfg_data["speed"] == 1.15

            # 4. POST /api/tts/synthesize returns valid WAV and never logs spoken text at INFO
            secret_phrase = "Akwaaba private phrase 98765."
            with caplog.at_level(logging.INFO, logger="core.tts.service"):
                synth = await client.post("/api/tts/synthesize", json={"text": secret_phrase})
            assert synth.status_code == 200
            assert synth.headers["content-type"] == "audio/wav"
            assert synth.headers["x-tts-model"] == "africa-tts"
            assert synth.headers["x-tts-language"] == "twi"
            assert synth.content[:4] == b"RIFF"
            assert "private phrase 98765" not in caplog.text
            assert backends["africa_tts"].synth_calls[-1]["voice_path"] is not None

            # 5. POST /api/tts/stream yields progressive SSE sentence WAV chunks
            long_text = (
                "First short sentence arrives immediately. "
                "Second sentence streams right behind it so playback feels instant. "
                "Third sentence wraps up the real-time speech response."
            )
            stream_resp = await client.post("/api/tts/stream", json={"text": long_text})
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]

            events: list[tuple[str, dict[str, Any]]] = []
            cur_evt = "message"
            for raw_line in stream_resp.text.splitlines():
                if raw_line.startswith("event:"):
                    cur_evt = raw_line.split(":", 1)[1].strip()
                elif raw_line.startswith("data:"):
                    events.append((cur_evt, json.loads(raw_line.split(":", 1)[1].strip())))

            evt_names = [e[0] for e in events]
            assert evt_names[0] == "tts.start"
            assert evt_names[-1] == "tts.done"
            chunks = [payload for name, payload in events if name == "tts.chunk"]
            assert len(chunks) >= 2
            first_wav = base64.b64decode(chunks[0]["audio_b64"])
            assert first_wav[:4] == b"RIFF"
            assert chunks[0]["was_warm"] is True

            # 5b. POST /api/tts/stream-pcm streams raw 16-bit mono PCM frames with low TTFA
            pcm_resp = await client.post(
                "/api/tts/stream-pcm",
                json={"text": long_text, "model_id": "africa-tts", "language": "twi"},
            )
            assert pcm_resp.status_code == 200
            assert pcm_resp.headers["content-type"] == "audio/pcm"
            assert pcm_resp.headers["x-tts-sample-rate"] == "24000"
            assert pcm_resp.headers["x-tts-channels"] == "1"
            assert pcm_resp.headers["x-tts-format"] == "pcm_s16le"
            assert pcm_resp.headers["x-tts-model"] == "africa-tts"
            assert pcm_resp.headers["x-tts-language"] == "twi"
            assert len(pcm_resp.content) > 0
            assert len(pcm_resp.content) % 2 == 0

            # 6. GET /api/tts/ps reports resident RAM metrics
            ps = await client.get("/api/tts/ps")
            assert ps.status_code == 200
            ps_body = ps.json()
            assert len(ps_body["models"]) == 1
            assert ps_body["models"][0]["model_id"] == "africa-tts"
            assert ps_body["models"][0]["jobs_completed"] >= 3

            # 7. OpenAI-compatible local POST /v1/audio/speech
            oai = await client.post(
                "/v1/audio/speech",
                json={"model": "africa-tts", "input": "Hello local speech!", "language": "en"},
            )
            assert oai.status_code == 200
            assert oai.content[:4] == b"RIFF"

            # 8. Custom model CRUD & built-in deletion protection
            reg = await client.post(
                "/api/tts/models",
                json={
                    "name": "Local Kokoro Server",
                    "repo_id": "kokoro-v1",
                    "backend": "openai_compatible",
                    "endpoint_url": "http://127.0.0.1:8880",
                },
            )
            assert reg.status_code == 201
            cid = reg.json()["id"]

            assert (await client.delete("/api/tts/models/africa-tts")).status_code == 400
            assert (await client.delete(f"/api/tts/models/{cid}")).status_code == 200
            assert (await client.delete(f"/api/tts/voices/{voice_id}")).status_code == 200

            # 9. Web UI spike.html exposes top-nav TTS controls next to Todos & app-wide AgentTTS
            page = await client.get("/")
            assert page.status_code == 200
            html = page.text
            assert 'id="topbarTtsBtn"' in html
            assert 'id="topbarTtsStopBtn"' in html
            assert 'id="ttsDialog"' in html
            assert 'id="readerSpeakBtn"' in html
            assert "window.AgentTTS" in html
            assert "/api/tts/stream" in html
            assert "/api/tts/stream-pcm" in html
            assert "pcmPlayer" in html


def test_tts_state_persists_across_restarts(tmp_path: Path) -> None:
    svc1, _ = _make_test_tts_service(tmp_path)
    svc1.register_custom_model(
        CreateTTSModelRequest(
            id="my-custom-tts",
            name="My Custom TTS",
            repo_id="AfriSpeech/africa-tts",
            backend="africa_tts",
            use_case="Test",
        )
    )
    svc1.update_config(
        UpdateTTSConfigRequest(
            active_model_id="africa-tts",
            language="yo",
            speed=1.25,
            auto_read=True,
        )
    )

    svc2, _ = _make_test_tts_service(tmp_path)
    st = svc2.get_state()
    assert st.active_model_id == "africa-tts"
    assert st.auto_read is True
    assert st.speed == 1.25
    by_id = {m.id: m for m in st.models}
    assert "my-custom-tts" in by_id
    assert by_id["africa-tts"].selected_language == "yo"


async def test_tts_fails_fast_when_local_model_not_pulled(tmp_path: Path) -> None:
    svc, _ = _make_test_tts_service(tmp_path)
    svc._require_local_cache = True
    svc._cache_dir = tmp_path

    with pytest.raises(TTSError) as exc:
        await svc.synthesize_wav("Hello world", model_id="africa-tts")
    assert exc.value.code == "tts_model_not_downloaded"
    assert exc.value.status_code == 409


def test_tts_migrates_legacy_africa_tts_turbo_state(tmp_path: Path) -> None:
    state_path = tmp_path / "tts_state.json"
    state_path.write_text(
        json.dumps(
            {
                "active_model_id": "africa-tts-turbo",
                "language_by_model": {"africa-tts-turbo": "swh"},
                "auto_read": True,
                "speed": 1.1,
            }
        ),
        encoding="utf-8",
    )
    svc, _ = _make_test_tts_service(tmp_path)
    st = svc.get_state()
    assert st.active_model_id == "africa-tts"
    by_id = {m.id: m for m in st.models}
    assert by_id["africa-tts"].selected_language == "swh"


def test_espeak_instant_backend_streams_pcm(tmp_path: Path) -> None:
    from core.tts.backends import EspeakInstantBackend, espeak_is_available

    if not espeak_is_available():
        pytest.skip("espeak-ng not installed")
    svc, _ = _make_test_tts_service(tmp_path)
    spec = svc._get_spec("espeak-instant")
    backend = EspeakInstantBackend()
    handle = backend.load(spec, device="cpu")
    chunks = list(backend.stream_pcm(handle, "Hello local speech test.", spec, language="en"))
    assert len(chunks) >= 1
    total_bytes = sum(len(pcm) for pcm, _ in chunks)
    assert total_bytes > 1000
    assert total_bytes % 2 == 0
    assert chunks[0][1] > 0


def test_pocket_tts_detects_nested_language_snapshot_cache(tmp_path: Path) -> None:
    from core.tts.backends import is_tts_repo_cached_locally
    from core.tts.catalog import default_builtin_tts_models

    spec = next(m for m in default_builtin_tts_models() if m.id == "pocket-tts-18m")
    assert is_tts_repo_cached_locally(spec, cache_dir=tmp_path) is False

    nested = (
        tmp_path
        / "models--kyutai--pocket-tts-without-voice-cloning"
        / "snapshots"
        / "a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
        / "languages"
        / "english_18m_2026-10"
        / "model.safetensors"
    )
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_bytes(b"fake-safetensors")

    assert is_tts_repo_cached_locally(spec, cache_dir=tmp_path) is True
