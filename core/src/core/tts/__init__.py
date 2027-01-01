"""Modular Text-to-Speech (TTS) package for Local Agent Core (AfriSpeech/africa-tts & more)."""

from core.tts.base import (
    CreateTTSModelRequest,
    RunningTTSModelInfo,
    SynthesizeRequest,
    TTSBackend,
    TTSBackendType,
    TTSError,
    TTSLanguageOption,
    TTSModelActionResponse,
    TTSModelSpec,
    TTSModelStatus,
    TTSRuntimeStatusResponse,
    TTSStateResponse,
    TTSVoiceInfo,
    UpdateTTSConfigRequest,
)
from core.tts.service import TTSService

__all__ = [
    "CreateTTSModelRequest",
    "RunningTTSModelInfo",
    "SynthesizeRequest",
    "TTSBackend",
    "TTSBackendType",
    "TTSError",
    "TTSLanguageOption",
    "TTSModelActionResponse",
    "TTSModelSpec",
    "TTSModelStatus",
    "TTSRuntimeStatusResponse",
    "TTSService",
    "TTSStateResponse",
    "TTSVoiceInfo",
    "UpdateTTSConfigRequest",
]
