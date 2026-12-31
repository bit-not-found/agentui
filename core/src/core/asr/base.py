"""Core ASR data schemas, exceptions, and pluggable backend protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ASRBackendType = Literal[
    "sunflower_whisper",
    "cohere_transcribe",
    "transformers_whisper",
    "faster_whisper",
    "openai_compatible",
]


class ASRError(Exception):
    """Typed error raised by ASR validation, runtime checks, or inference backends."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "asr_error",
        status_code: int = 500,
        install_hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.install_hint = install_hint


class ASRLanguageOption(BaseModel):
    """A selectable language supported by an ASR model."""

    code: str = Field(..., min_length=1, max_length=32)
    label: str = Field(..., min_length=1, max_length=80)
    whisper_code: str | None = Field(
        default=None,
        description="Optional remapped Whisper language code (e.g. for Sunflower CTranslate2)",
    )


class ASRModelSpec(BaseModel):
    """Static + configurable metadata for a pluggable ASR model."""

    id: str = Field(..., min_length=1, max_length=80, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    name: str = Field(..., min_length=1, max_length=120)
    repo_id: str = Field(..., min_length=1, max_length=256)
    backend: ASRBackendType
    use_case: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=600)
    size_label: str = Field(default="", max_length=80)
    homepage_url: str | None = Field(default=None, max_length=400)
    supports_auto_language: bool = True
    default_language: str | None = Field(default="en", max_length=32)
    languages: list[ASRLanguageOption] = Field(default_factory=list)
    supports_transcript_mode: bool = False
    default_transcript_mode: Literal["clean", "verbatim"] | None = None
    endpoint_url: str | None = Field(default=None, max_length=400)
    api_key_env: str | None = Field(default=None, max_length=80)
    compute_type: str | None = Field(default=None, max_length=40)
    requires_hf_auth: bool = False
    custom: bool = False
    recommended: bool = False


class ASRModelStatus(ASRModelSpec):
    """Model spec enriched with live runtime readiness, loaded state, and active preferences."""

    active: bool = False
    loaded: bool = False
    cached_locally: bool = False
    pulling: bool = False
    runtime_available: bool = False
    runtime_error: str | None = None
    install_hint: str | None = None
    selected_language: str | None = None
    selected_transcript_mode: str | None = None


class RunningASRModelInfo(BaseModel):
    """Ollama-style live status of an ASR model currently resident in RAM/VRAM."""

    model_id: str
    name: str
    repo_id: str
    backend: str
    device: str
    compute_type: str
    loaded_at: int
    last_used_at: int
    idle_seconds: float
    keep_alive_seconds: int
    jobs_completed: int = 0
    avg_processing_ms: float | None = None
    avg_rtf: float | None = None


class ASRRuntimeStatusResponse(BaseModel):
    """Response for GET /api/asr/ps (Ollama-style running ASR inspector)."""

    device: str
    cpu_threads: int
    queue_depth: int = 0
    warming_up: bool = False
    warming_model_id: str | None = None
    active_downloads: list[str] = Field(default_factory=list)
    models: list[RunningASRModelInfo] = Field(default_factory=list)


class ASRStateResponse(BaseModel):
    """Response for GET /api/asr/models."""

    active_model_id: str
    device: str
    cpu_threads: int = 2
    ffmpeg_available: bool
    hf_authenticated: bool = False
    warming_up: bool = False
    warming_model_id: str | None = None
    queue_depth: int = 0
    loaded_model_ids: list[str] = Field(default_factory=list)
    models: list[ASRModelStatus] = Field(default_factory=list)


class UpdateASRConfigRequest(BaseModel):
    """Payload for PATCH /api/asr/config."""

    model_config = ConfigDict(extra="forbid")

    active_model_id: str | None = Field(default=None, min_length=1, max_length=80)
    language: str | None = Field(default=None, max_length=32)
    transcript_mode: Literal["clean", "verbatim"] | None = None


class CreateASRModelRequest(BaseModel):
    """Payload for POST /api/asr/models to register a custom modular ASR model."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(default=None, min_length=1, max_length=80)
    name: str = Field(..., min_length=1, max_length=120)
    repo_id: str = Field(..., min_length=1, max_length=256)
    backend: ASRBackendType = "transformers_whisper"
    use_case: str = Field(default="Custom Model", min_length=1, max_length=80)
    description: str = Field(default="", max_length=600)
    size_label: str = Field(default="Custom", max_length=80)
    homepage_url: str | None = Field(default=None, max_length=400)
    supports_auto_language: bool = True
    default_language: str | None = Field(default="en", max_length=32)
    languages: list[ASRLanguageOption] = Field(default_factory=list)
    supports_transcript_mode: bool = False
    default_transcript_mode: Literal["clean", "verbatim"] | None = None
    endpoint_url: str | None = Field(default=None, max_length=400)
    api_key_env: str | None = Field(default=None, max_length=80)
    compute_type: str | None = Field(default=None, max_length=40)


class ASRModelActionResponse(BaseModel):
    """Response for load/unload/delete ASR model actions."""

    model_id: str
    status: str


class TranscribeResult(BaseModel):
    """Structured result returned by POST /api/asr/transcribe."""

    text: str
    model_id: str
    model_name: str
    backend: str
    language: str | None = None
    detected_language: str | None = None
    transcript_mode: str | None = None
    duration_seconds: float | None = None
    processing_ms: float
    queue_wait_ms: float = 0.0
    was_warm: bool = False
    device: str = "cpu"


class ASRBackend(ABC):
    """Pluggable ASR inference engine interface.

    Each backend encapsulates a specific runtime (e.g., Cohere Transcribe 2.0 Nano,
    Faster-Whisper CTranslate2, Sunflower Whisper, generic HuggingFace Whisper,
    or an OpenAI-compatible HTTP endpoint).
    """

    backend_type: ASRBackendType

    @abstractmethod
    def check_runtime(self) -> tuple[bool, str | None, str | None]:
        """Return `(available, error_reason, install_hint)` without loading weights."""

    @abstractmethod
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
    ) -> Any:
        """Load and return an opaque runtime handle for `spec`."""

    def warmup(self, handle: Any, spec: ASRModelSpec) -> None:
        """Run an optional tiny dummy pass so CPU/GPU kernels are hot before first request."""
        del handle, spec

    def unload(self, handle: Any) -> None:
        """Release model memory/resources (optional override)."""
        del handle

    @abstractmethod
    def transcribe(
        self,
        handle: Any,
        wav_path: Path,
        spec: ASRModelSpec,
        *,
        language: str | None = None,
        transcript_mode: str | None = None,
    ) -> tuple[str, str | None]:
        """Transcribe a normalized 16kHz mono PCM WAV file.

        Returns `(text, detected_language)`.
        """
