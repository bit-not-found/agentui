"""Core TTS schemas, exceptions, and pluggable backend interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TTSBackendType = Literal["africa_tts", "pocket_tts", "espeak_instant", "openai_compatible"]


class TTSError(Exception):
    """Typed error raised by TTS validation, runtime checks, or synthesis backends."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "tts_error",
        status_code: int = 500,
        install_hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.install_hint = install_hint


class TTSLanguageOption(BaseModel):
    """A selectable speech synthesis language."""

    code: str = Field(..., min_length=1, max_length=32)
    label: str = Field(..., min_length=1, max_length=80)
    region: str = Field(default="", max_length=40)


class TTSVoiceInfo(BaseModel):
    """A user-uploaded reference voice clip for zero-shot voice cloning."""

    id: str
    name: str
    filename: str
    duration_seconds: float | None = None
    created_at: int


class TTSModelSpec(BaseModel):
    """Static + configurable metadata for a modular TTS model."""

    id: str = Field(..., min_length=1, max_length=80, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str = Field(..., min_length=1, max_length=120)
    repo_id: str = Field(..., min_length=1, max_length=256)
    model_variant: str = Field(default="africa-tts", min_length=1, max_length=120)
    backend: TTSBackendType = "africa_tts"
    use_case: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=600)
    size_label: str = Field(default="", max_length=80)
    homepage_url: str | None = Field(default=None, max_length=400)
    sample_rate: int = Field(default=24000, ge=8000, le=96000)
    default_language: str = Field(default="en", min_length=1, max_length=32)
    languages: list[TTSLanguageOption] = Field(default_factory=list)
    supports_voice_cloning: bool = True
    supports_streaming: bool = True
    endpoint_url: str | None = Field(default=None, max_length=400)
    api_key_env: str | None = Field(default=None, max_length=80)
    custom: bool = False
    recommended: bool = False


class TTSModelStatus(TTSModelSpec):
    """TTS model spec enriched with local cache, RAM state, and active preferences."""

    active: bool = False
    loaded: bool = False
    cached_locally: bool = False
    pulling: bool = False
    runtime_available: bool = False
    runtime_error: str | None = None
    install_hint: str | None = None
    selected_language: str = "en"
    selected_voice_id: str | None = None


class RunningTTSModelInfo(BaseModel):
    """Ollama-style live status of a TTS model currently resident in RAM/VRAM."""

    model_id: str
    name: str
    repo_id: str
    backend: str
    device: str
    sample_rate: int
    loaded_at: int
    last_used_at: int
    idle_seconds: float
    keep_alive_seconds: int
    jobs_completed: int = 0
    avg_processing_ms: float | None = None
    avg_rtf: float | None = None


class TTSRuntimeStatusResponse(BaseModel):
    """Response for GET /api/tts/ps."""

    device: str
    cpu_threads: int
    queue_depth: int = 0
    warming_up: bool = False
    warming_model_id: str | None = None
    active_downloads: list[str] = Field(default_factory=list)
    models: list[RunningTTSModelInfo] = Field(default_factory=list)


class TTSStateResponse(BaseModel):
    """Response for GET /api/tts/models."""

    active_model_id: str
    device: str
    cpu_threads: int = 2
    espeak_available: bool = False
    ffmpeg_available: bool = False
    auto_read: bool = False
    speed: float = 1.0
    warming_up: bool = False
    warming_model_id: str | None = None
    queue_depth: int = 0
    loaded_model_ids: list[str] = Field(default_factory=list)
    voices: list[TTSVoiceInfo] = Field(default_factory=list)
    models: list[TTSModelStatus] = Field(default_factory=list)


class UpdateTTSConfigRequest(BaseModel):
    """Payload for PATCH /api/tts/config."""

    model_config = ConfigDict(extra="forbid")

    active_model_id: str | None = Field(default=None, min_length=1, max_length=80)
    language: str | None = Field(default=None, min_length=1, max_length=32)
    voice_id: str | None = Field(default=None, max_length=80)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    auto_read: bool | None = None


class CreateTTSModelRequest(BaseModel):
    """Payload for POST /api/tts/models to register a custom modular TTS model."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, min_length=1, max_length=80)
    name: str = Field(..., min_length=1, max_length=120)
    repo_id: str = Field(..., min_length=1, max_length=256)
    model_variant: str | None = Field(default=None, max_length=120)
    backend: TTSBackendType = "africa_tts"
    use_case: str = Field(default="Custom TTS", min_length=1, max_length=80)
    description: str = Field(default="", max_length=600)
    size_label: str = Field(default="Custom", max_length=80)
    homepage_url: str | None = Field(default=None, max_length=400)
    sample_rate: int = Field(default=24000, ge=8000, le=96000)
    default_language: str = Field(default="en", min_length=1, max_length=32)
    languages: list[TTSLanguageOption] = Field(default_factory=list)
    supports_voice_cloning: bool = True
    endpoint_url: str | None = Field(default=None, max_length=400)
    api_key_env: str | None = Field(default=None, max_length=80)


class SynthesizeRequest(BaseModel):
    """Payload for POST /api/tts/synthesize and POST /api/tts/stream."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=20_000)
    model_id: str | None = Field(default=None, min_length=1, max_length=80)
    language: str | None = Field(default=None, max_length=32)
    voice_id: str | None = Field(default=None, max_length=80)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    clean_markdown: bool = True


class TTSModelActionResponse(BaseModel):
    """Response for load/unload/delete TTS actions."""

    model_id: str
    status: str


class TTSBackend(ABC):
    """Pluggable TTS inference engine interface."""

    backend_type: TTSBackendType

    @abstractmethod
    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        """Return `(available, error_reason, install_hint)` without loading weights."""

    @abstractmethod
    def load(
        self,
        spec: TTSModelSpec,
        *,
        device: str,
        cache_dir: Path | None = None,
        hf_token: str | None = None,
        local_files_only: bool = False,
        cpu_threads: int = 2,
    ) -> Any:
        """Load and return an opaque runtime handle for `spec`."""

    def warmup(self, handle: Any, spec: TTSModelSpec) -> None:
        """Optional tiny warmup pass so CPU kernels are primed before first audio chunk."""
        del handle, spec

    def unload(self, handle: Any) -> None:
        """Release resident TTS model memory."""
        del handle

    @abstractmethod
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
        """Synthesize `text` to signed 16-bit mono PCM bytes and return `(pcm_bytes, sr)`."""

    def stream_pcm(
        self,
        handle: Any,
        text: str,
        spec: TTSModelSpec,
        *,
        language: str,
        voice_path: Path | None = None,
        speed: float = 1.0,
    ) -> Iterator[tuple[bytes, int]]:
        """Yield progressive `(pcm_bytes, sample_rate)` chunks for low-latency playback."""
        yield self.synthesize_pcm(
            handle,
            text,
            spec,
            language=language,
            voice_path=voice_path,
            speed=speed,
        )
