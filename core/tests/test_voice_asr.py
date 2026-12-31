"""Unit and API tests for modular Voice Transcription (ASR) and Web UI hooks."""

from __future__ import annotations

import io
import logging
import math
import struct
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.asr.audio import ffmpeg_is_available, normalize_audio_to_wav
from core.asr.backends import (
    CohereTranscribeBackend,
    _resolve_sunflower_language_code,
    _TransformersHandle,
    _wrap_asr_exception,
    detect_cpu_threads,
    is_repo_cached_locally,
)
from core.asr.base import ASRBackend, ASRBackendType, ASRError, ASRModelSpec
from core.asr.service import ASRService
from core.config import Settings
from core.main import create_app


def _make_wav_bytes(
    *,
    duration_s: float = 0.5,
    sample_rate: int = 16000,
    channels: int = 1,
    freq_hz: float = 440.0,
) -> bytes:
    """Generate a valid PCM16 WAV clip in memory."""
    num_frames = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples: list[int] = []
        for i in range(num_frames):
            val = int(12000 * math.sin(2 * math.pi * freq_hz * (i / sample_rate)))
            for _ in range(channels):
                samples.append(val)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class _FakeASRBackend(ASRBackend):
    """Deterministic in-memory ASR backend for offline testing."""

    def __init__(
        self,
        backend_type: ASRBackendType,
        *,
        available: bool = True,
        transcript_prefix: str = "fake",
    ) -> None:
        self.backend_type = backend_type
        self.available = available
        self.transcript_prefix = transcript_prefix
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.transcribe_calls: list[dict[str, Any]] = []

    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        if not self.available:
            return False, "Fake runtime missing", "cd core && uv sync --extra asr"
        return True, None, None

    def load(
        self,
        spec: ASRModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
        cpu_int8: bool = False,
    ) -> dict[str, Any]:
        del device, cache_dir, hf_token, local_files_only, cpu_threads, cpu_int8
        if not self.available:
            raise ASRError(
                f"Runtime missing for {spec.id}",
                code="asr_runtime_missing",
                status_code=503,
                install_hint="cd core && uv sync --extra asr",
            )
        self.load_calls.append(spec.id)
        return {"spec_id": spec.id}

    def unload(self, handle: Any) -> None:
        self.unload_calls.append(str(handle.get("spec_id")))

    def transcribe(
        self,
        handle: Any,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        assert wav_path.exists()
        self.transcribe_calls.append(
            {
                "spec_id": spec.id,
                "language": language,
                "transcript_mode": transcript_mode,
                "handle": handle,
            }
        )
        lang_tag = language or "auto"
        mode_tag = f" [{transcript_mode}]" if transcript_mode else ""
        return (
            f"{self.transcript_prefix} transcript ({spec.id}, {lang_tag}){mode_tag}",
            lang_tag if lang_tag != "auto" else "en",
        )


def _make_test_asr_service(
    tmp_path: Path,
) -> tuple[ASRService, dict[ASRBackendType, _FakeASRBackend]]:
    backends: dict[ASRBackendType, _FakeASRBackend] = {
        "sunflower_whisper": _FakeASRBackend("sunflower_whisper", transcript_prefix="Sunflower"),
        "cohere_transcribe": _FakeASRBackend("cohere_transcribe", transcript_prefix="Cohere"),
        "faster_whisper": _FakeASRBackend("faster_whisper", transcript_prefix="FasterWhisper"),
        "transformers_whisper": _FakeASRBackend(
            "transformers_whisper", transcript_prefix="Transformers"
        ),
        "openai_compatible": _FakeASRBackend("openai_compatible", transcript_prefix="RemoteHTTP"),
    }
    svc = ASRService(
        default_model_id="cohere-transcribe-2-nano",
        device="cpu",
        preload_on_startup=False,
        max_loaded_models=1,
        models_path=tmp_path / "asr_models.json",
        state_path=tmp_path / "asr_state.json",
        backends=backends,
    )
    return svc, backends


def test_builtin_catalog_contains_sunflower_and_cohere_models(tmp_path: Path) -> None:
    svc, _ = _make_test_asr_service(tmp_path)
    state = svc.get_state()

    assert state.active_model_id == "cohere-transcribe-2-nano"
    assert detect_cpu_threads(0) >= 1
    by_id = {m.id: m for m in state.models}

    assert "cohere-transcribe-2-nano" in by_id
    cohere = by_id["cohere-transcribe-2-nano"]
    assert cohere.repo_id == "CohereLabs/cohere-transcribe-2.0-nano"
    assert cohere.backend == "cohere_transcribe"
    assert cohere.active is True
    assert cohere.default_language == "en"
    assert cohere.supports_transcript_mode is True
    assert cohere.default_transcript_mode == "clean"
    cohere_langs = {lang.code for lang in cohere.languages}
    expected_cohere = {
        "auto",
        "en",
        "fr",
        "de",
        "es",
        "it",
        "pt",
        "nl",
        "pl",
        "el",
        "ar",
        "zh",
        "ja",
        "ko",
        "vi",
    }
    assert expected_cohere <= cohere_langs

    assert "distil-small-en" in by_id
    assert by_id["distil-small-en"].default_language == "en"
    assert by_id["distil-small-en"].backend == "faster_whisper"

    assert "sunflower-51" in by_id
    sunflower = by_id["sunflower-51"]
    assert sunflower.repo_id == "Sunbird/SunflowerASR-51-african-languages"
    assert sunflower.backend == "sunflower_whisper"
    lang_codes = {lang.code for lang in sunflower.languages}
    assert {"eng", "swa", "lug", "ach", "hau", "yor", "zul", "xho", "amh", "som"} <= lang_codes

    assert "sunflower-51-fast" in by_id
    assert by_id["sunflower-51-fast"].backend == "faster_whisper"


def test_sunflower_language_mapping_uses_repo_map_and_fallbacks(tmp_path: Path) -> None:
    svc, _ = _make_test_asr_service(tmp_path)
    spec = svc._get_spec("sunflower-51")

    assert _resolve_sunflower_language_code(spec, {}, "auto") is None
    assert _resolve_sunflower_language_code(spec, {}, "lug") == "sd"
    assert _resolve_sunflower_language_code(spec, {}, "ach") == "su"
    assert _resolve_sunflower_language_code(spec, {}, "swa") == "sw"
    assert _resolve_sunflower_language_code(spec, {}, "eng") == "en"
    assert _resolve_sunflower_language_code(spec, {"lug": "custom_lug"}, "lug") == "custom_lug"


def test_audio_normalization_wav_fast_path_and_validation() -> None:
    wav_16k = _make_wav_bytes(duration_s=0.4, sample_rate=16000, channels=1)
    norm = normalize_audio_to_wav(wav_16k, filename="clip.wav", content_type="audio/wav")
    try:
        assert norm.wav_path.exists()
        assert 0.35 <= norm.duration_seconds <= 0.45
    finally:
        norm.cleanup()
    assert not norm.temp_dir.exists()

    with pytest.raises(ASRError) as exc_empty:
        normalize_audio_to_wav(b"", filename="empty.wav")
    assert exc_empty.value.code == "empty_audio"
    assert exc_empty.value.status_code == 400

    with pytest.raises(ASRError) as exc_short:
        normalize_audio_to_wav(_make_wav_bytes(duration_s=0.02), filename="tiny.wav")
    assert exc_short.value.code == "audio_too_short"

    with pytest.raises(ASRError) as exc_ext:
        normalize_audio_to_wav(b"not-audio", filename="notes.pdf", content_type="application/pdf")
    assert exc_ext.value.code == "unsupported_audio_format"
    assert exc_ext.value.status_code == 415


@pytest.mark.skipif(not ffmpeg_is_available(), reason="ffmpeg not installed")
def test_audio_normalization_resamples_stereo_44k_via_ffmpeg() -> None:
    stereo_44k = _make_wav_bytes(duration_s=0.35, sample_rate=44100, channels=2)
    norm = normalize_audio_to_wav(stereo_44k, filename="stereo.wav", content_type="audio/wav")
    try:
        with wave.open(str(norm.wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
            assert wf.getsampwidth() == 2
        assert 0.3 <= norm.duration_seconds <= 0.45
    finally:
        norm.cleanup()


def test_cohere_backend_invokes_apply_transcription_request(tmp_path: Path) -> None:
    """Verify CohereTranscribeBackend calls apply_transcription_request with clean mode."""
    import sys
    import types

    calls: dict[str, Any] = {}

    class _FakeInputs(dict):
        def to(self, device: str, dtype: Any = None) -> _FakeInputs:
            calls["to"] = (device, dtype)
            return self

    class _FakeProcessor:
        def apply_transcription_request(
            self,
            audio: Any,
            language: str | None = None,
            transcript_mode: str = "verbatim",
        ) -> _FakeInputs:
            calls["audio"] = audio
            calls["language"] = language
            calls["transcript_mode"] = transcript_mode
            return _FakeInputs(input_features="tensor")

        def decode(self, outputs: Any, skip_special_tokens: bool = True) -> list[str]:
            calls["decode_outputs"] = outputs
            calls["skip_special_tokens"] = skip_special_tokens
            return ["Bonjour le monde"]

    class _FakeModel:
        def generate(self, **kwargs: Any) -> str:
            calls["generate_kwargs"] = kwargs
            return "generated_ids"

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = _FakeNoGrad  # type: ignore[attr-defined]
    prev_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        wav_path = tmp_path / "sample.wav"
        wav_path.write_bytes(_make_wav_bytes(duration_s=0.3))
        svc, _ = _make_test_asr_service(tmp_path)
        spec = svc._get_spec("cohere-transcribe-2-nano")
        handle = _TransformersHandle(
            processor=_FakeProcessor(),
            model=_FakeModel(),
            device="cpu",
            dtype="float32",
            compute_type="float32",
            language_map={},
        )
        backend = CohereTranscribeBackend()
        text, detected = backend.transcribe(
            handle,
            wav_path,
            spec,
            language="fr",
            transcript_mode="clean",
        )
        assert text == "Bonjour le monde"
        assert detected == "fr"
        assert calls["language"] == "fr"
        assert calls["transcript_mode"] == "clean"
        assert calls["to"] == ("cpu", "float32")
    finally:
        if prev_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_torch


async def test_asr_api_switch_models_transcribe_lru_and_custom_models(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    svc, backends = _make_test_asr_service(tmp_path)
    cfg = Settings(
        db_path=tmp_path / "test.db",
        asr_models_path=tmp_path / "asr_models.json",
        asr_state_path=tmp_path / "asr_state.json",
    )
    app = create_app(settings=cfg, asr_service=svc, register_default_tools=False)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. GET /api/asr/models returns Cohere Nano active by default (English)
            r = await client.get("/api/asr/models")
            assert r.status_code == 200
            data = r.json()
            assert data["active_model_id"] == "cohere-transcribe-2-nano"
            assert len(data["models"]) >= 5

            # 2. Transcribe with Sunflower 51 (Luganda) and verify no speech text logged at INFO
            wav_bytes = _make_wav_bytes(duration_s=0.4)
            with caplog.at_level(logging.INFO, logger="core.asr.service"):
                tr1 = await client.post(
                    "/api/asr/transcribe",
                    files={"file": ("voice.wav", wav_bytes, "audio/wav")},
                    data={"model_id": "sunflower-51", "language": "lug"},
                )
            assert tr1.status_code == 200
            body1 = tr1.json()
            assert body1["model_id"] == "sunflower-51"
            assert body1["text"] == "Sunflower transcript (sunflower-51, lug)"
            assert body1["was_warm"] is False
            assert body1["duration_seconds"] == pytest.approx(0.4, abs=0.05)
            assert "Sunflower transcript" not in caplog.text

            # 3. Switch to Cohere Transcribe 2.0 Nano (French + clean) via PATCH /api/asr/config
            cfg_resp = await client.patch(
                "/api/asr/config",
                json={
                    "active_model_id": "cohere-transcribe-2-nano",
                    "language": "fr",
                    "transcript_mode": "clean",
                },
            )
            assert cfg_resp.status_code == 200
            assert cfg_resp.json()["active_model_id"] == "cohere-transcribe-2-nano"

            # 4. Transcribe with Cohere — LRU evicts Sunflower since max_loaded_models=1
            tr2 = await client.post(
                "/api/asr/transcribe",
                files={"file": ("euro.wav", wav_bytes, "audio/wav")},
            )
            assert tr2.status_code == 200
            body2 = tr2.json()
            assert body2["model_id"] == "cohere-transcribe-2-nano"
            assert body2["transcript_mode"] == "clean"
            assert body2["text"] == "Cohere transcript (cohere-transcribe-2-nano, fr) [clean]"
            assert "sunflower-51" in backends["sunflower_whisper"].unload_calls
            assert "cohere-transcribe-2-nano" in backends["cohere_transcribe"].load_calls

            # 4b. Second call hits warm resident model in RAM + check Ollama-style /api/asr/ps
            tr2_warm = await client.post(
                "/api/asr/transcribe",
                files={"file": ("euro2.wav", wav_bytes, "audio/wav")},
            )
            assert tr2_warm.status_code == 200
            assert tr2_warm.json()["was_warm"] is True

            ps = await client.get("/api/asr/ps")
            assert ps.status_code == 200
            ps_data = ps.json()
            assert len(ps_data["models"]) == 1
            assert ps_data["models"][0]["model_id"] == "cohere-transcribe-2-nano"
            assert ps_data["models"][0]["jobs_completed"] == 2

            # 4c. OpenAI-compatible local /v1/audio/transcriptions endpoint
            oai = await client.post(
                "/v1/audio/transcriptions",
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
                data={"model": "cohere-transcribe-2-nano", "response_format": "verbose_json"},
            )
            assert oai.status_code == 200
            oai_body = oai.json()
            assert oai_body["model"] == "cohere-transcribe-2-nano"
            assert oai_body["was_warm"] is True
            assert "Cohere transcript" in oai_body["text"]

            # 5. Unload Cohere explicitly
            ul = await client.post("/api/asr/models/cohere-transcribe-2-nano/unload")
            assert ul.status_code == 200
            assert ul.json()["status"] == "unloaded"

            # 6. Register custom modular ASR model and transcribe with it
            reg = await client.post(
                "/api/asr/models",
                json={
                    "name": "Local vLLM Cohere Nano",
                    "repo_id": "CohereLabs/cohere-transcribe-2.0-nano-vllm",
                    "backend": "openai_compatible",
                    "use_case": "Fast Local Server",
                    "endpoint_url": "http://127.0.0.1:8000",
                    "supports_transcript_mode": True,
                    "default_transcript_mode": "verbatim",
                },
            )
            assert reg.status_code == 201
            custom = reg.json()
            assert custom["custom"] is True
            custom_id = custom["id"]

            tr3 = await client.post(
                "/api/asr/transcribe",
                files={"file": ("clip.wav", wav_bytes, "audio/wav")},
                data={"model_id": custom_id, "language": "de"},
            )
            assert tr3.status_code == 200
            assert tr3.json()["model_id"] == custom_id
            assert tr3.json()["backend"] == "openai_compatible"

            # 7. Built-in models cannot be deleted; custom models can be deleted
            del_builtin = await client.delete("/api/asr/models/sunflower-51")
            assert del_builtin.status_code == 400

            del_custom = await client.delete(f"/api/asr/models/{custom_id}")
            assert del_custom.status_code == 200
            assert del_custom.json()["status"] == "deleted"

            # 8. Web UI spike.html includes the mic button, recording bar, and modular ASR modal
            page = await client.get("/")
            assert page.status_code == 200
            html = page.text
            assert 'id="voiceMicBtn"' in html
            assert 'id="voiceSettingsBtn"' in html
            assert 'id="voiceRecordingBar"' in html
            assert 'id="voiceDialog"' in html
            assert "/api/asr/transcribe" in html


def test_asr_state_persists_across_restarts(tmp_path: Path) -> None:
    svc1, _ = _make_test_asr_service(tmp_path)
    from core.asr.base import CreateASRModelRequest, UpdateASRConfigRequest

    svc1.register_custom_model(
        CreateASRModelRequest(
            id="my-custom-asr",
            name="My Custom ASR",
            repo_id="openai/whisper-tiny",
            backend="transformers_whisper",
            use_case="Tiny Test",
        )
    )
    svc1.update_config(
        UpdateASRConfigRequest(
            active_model_id="cohere-transcribe-2-nano",
            language="de",
            transcript_mode="verbatim",
        )
    )

    svc2, _ = _make_test_asr_service(tmp_path)
    state = svc2.get_state()
    assert state.active_model_id == "cohere-transcribe-2-nano"
    by_id = {m.id: m for m in state.models}
    assert "my-custom-asr" in by_id
    assert by_id["cohere-transcribe-2-nano"].selected_language == "de"
    assert by_id["cohere-transcribe-2-nano"].selected_transcript_mode == "verbatim"


def test_gated_repo_error_wrapping_and_local_cache_detection(tmp_path: Path) -> None:
    svc, _ = _make_test_asr_service(tmp_path)
    sunflower_spec = svc._get_spec("sunflower-51")

    class GatedRepoError(Exception):
        pass

    err = _wrap_asr_exception(
        GatedRepoError("401 Client Error: Cannot access gated repo"),
        sunflower_spec,
        phase="model loading",
    )
    assert err.code == "asr_gated_repo"
    assert err.status_code == 403
    assert err.install_hint == "cd core && uv run --no-sync hf auth login"

    # Stale refs-only folder must NOT be reported as cached
    stale_repo = tmp_path / "models--Sunbird--SunflowerASR-51-african-languages"
    (stale_repo / "refs").mkdir(parents=True)
    (stale_repo / "refs" / "main").write_text("deadbeef", encoding="utf-8")
    assert (
        is_repo_cached_locally("Sunbird/SunflowerASR-51-african-languages", cache_dir=tmp_path)
        is False
    )

    # Actual snapshot containing model.safetensors IS reported as cached
    snap = stale_repo / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"weights")
    assert (
        is_repo_cached_locally("Sunbird/SunflowerASR-51-african-languages", cache_dir=tmp_path)
        is True
    )


async def test_transcribe_fails_fast_when_local_model_not_pulled(tmp_path: Path) -> None:
    """Real-cache mode returns 409 immediately instead of silently downloading on transcribe."""
    svc, _ = _make_test_asr_service(tmp_path)
    svc._require_local_cache = True
    svc._cache_dir = tmp_path
    wav_bytes = _make_wav_bytes(duration_s=0.3)

    with pytest.raises(ASRError) as exc_info:
        await svc.transcribe_bytes(
            wav_bytes,
            filename="clip.wav",
            model_id="distil-small-en",
        )
    assert exc_info.value.code == "asr_model_not_downloaded"
    assert exc_info.value.status_code == 409
