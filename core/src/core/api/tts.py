"""Ollama-style Local Text-to-Speech (TTS) REST API + OpenAI-compatible /v1/audio/speech."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from core.agent.events import format_sse_frame
from core.tts.base import (
    CreateTTSModelRequest,
    SynthesizeRequest,
    TTSError,
    TTSModelActionResponse,
    TTSModelStatus,
    TTSRuntimeStatusResponse,
    TTSStateResponse,
    TTSVoiceInfo,
    UpdateTTSConfigRequest,
)
from core.tts.service import TTSService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/tts", tags=["tts"])
openai_tts_router = APIRouter(prefix="/v1/audio", tags=["openai-audio"])


class OpenAISpeechRequest(BaseModel):
    """OpenAI-compatible POST /v1/audio/speech request body."""

    model_config = ConfigDict(extra="allow")

    model: str | None = Field(default=None, max_length=120)
    input: str = Field(..., min_length=1, max_length=20_000)
    voice: str | None = Field(default=None, max_length=80)
    language: str | None = Field(default=None, max_length=32)
    response_format: str = Field(default="wav", max_length=20)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)


def _get_tts(request: Request) -> TTSService:
    return request.app.state.tts_service


def _raise_tts_http(exc: TTSError) -> HTTPException:
    detail: dict[str, Any] = {
        "code": exc.code,
        "message": exc.message,
    }
    if exc.install_hint:
        detail["install_hint"] = exc.install_hint
    return HTTPException(status_code=exc.status_code, detail=detail)


@router.get("/models", response_model=TTSStateResponse)
async def list_tts_models(request: Request) -> TTSStateResponse:
    """List built-in and custom TTS models, local cache, RAM state, voices, and prefs."""
    return _get_tts(request).get_state()


@router.get("/ps", response_model=TTSRuntimeStatusResponse)
async def list_running_tts_models(request: Request) -> TTSRuntimeStatusResponse:
    """List TTS models currently resident in RAM/VRAM, queue depth, and RTF metrics."""
    return _get_tts(request).get_ps()


@router.patch("/config", response_model=TTSStateResponse)
async def update_tts_config(
    request: Request,
    body: UpdateTTSConfigRequest,
) -> TTSStateResponse:
    """Update active TTS model, language, cloned voice, playback speed, or auto-read."""
    try:
        return _get_tts(request).update_config(body)
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.post(
    "/models",
    response_model=TTSModelStatus,
    status_code=status.HTTP_201_CREATED,
)
async def register_tts_model(
    request: Request,
    body: CreateTTSModelRequest,
) -> TTSModelStatus:
    """Register a custom modular TTS model."""
    try:
        return _get_tts(request).register_custom_model(body)
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.delete("/models/{model_id}", response_model=TTSModelActionResponse)
async def delete_tts_model(request: Request, model_id: str) -> TTSModelActionResponse:
    """Remove a user-registered custom TTS model."""
    try:
        await _get_tts(request).delete_custom_model(model_id)
        return TTSModelActionResponse(model_id=model_id, status="deleted")
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.post("/models/{model_id}/pull")
async def pull_tts_model(request: Request, model_id: str) -> StreamingResponse:
    """Download a TTS model locally with Ollama-style SSE progress events."""
    svc = _get_tts(request)
    try:
        svc._get_spec(model_id)
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for event_name, payload in svc.pull_model_stream(model_id, auto_load=True):
                yield format_sse_frame(event_name, payload)
        except TTSError as exc:
            err: dict[str, Any] = {"model_id": model_id, "code": exc.code, "message": exc.message}
            if exc.install_hint:
                err["install_hint"] = exc.install_hint
            yield format_sse_frame("error", err)

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/models/{model_id}/load", response_model=TTSModelStatus)
async def load_tts_model(
    request: Request,
    model_id: str,
    allow_download: bool = False,
) -> TTSModelStatus:
    """Load and warm a locally downloaded TTS model into resident RAM."""
    try:
        return await _get_tts(request).load_model(model_id, allow_download=allow_download)
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.post("/models/{model_id}/unload", response_model=TTSModelActionResponse)
async def unload_tts_model(request: Request, model_id: str) -> TTSModelActionResponse:
    """Unload a resident TTS model from RAM/VRAM immediately."""
    try:
        unloaded = await _get_tts(request).unload_model(model_id)
        return TTSModelActionResponse(
            model_id=model_id,
            status="unloaded" if unloaded else "not_loaded",
        )
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.post("/voices", response_model=TTSVoiceInfo, status_code=status.HTTP_201_CREATED)
async def upload_reference_voice(
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(default="Custom Voice"),
) -> TTSVoiceInfo:
    """Upload a 3–10s audio clip for zero-shot voice cloning in Africa TTS."""
    audio_bytes = await file.read()
    try:
        return await _get_tts(request).save_reference_voice(
            audio_bytes,
            name=name,
            filename=file.filename or "voice.wav",
            content_type=file.content_type,
        )
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.delete("/voices/{voice_id}", response_model=TTSModelActionResponse)
async def delete_reference_voice(request: Request, voice_id: str) -> TTSModelActionResponse:
    """Delete a stored voice cloning reference clip."""
    try:
        _get_tts(request).delete_reference_voice(voice_id)
        return TTSModelActionResponse(model_id=voice_id, status="deleted")
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc


@router.post("/synthesize")
async def synthesize_speech(request: Request, body: SynthesizeRequest) -> Response:
    """Synthesize speech as WAV via the resident FIFO TTS worker queue."""
    try:
        audio = await _get_tts(request).synthesize_wav(
            body.text,
            model_id=body.model_id,
            language=body.language,
            voice_id=body.voice_id,
            speed=body.speed,
            clean_markdown=body.clean_markdown,
        )
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc

    return Response(
        content=audio.wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-TTS-Model": audio.model_id,
            "X-TTS-Language": audio.language,
            "X-TTS-Duration-S": str(audio.duration_seconds),
            "X-TTS-Processing-Ms": str(audio.processing_ms),
            "X-TTS-Queue-Ms": str(audio.queue_wait_ms),
            "X-TTS-Warm": "1" if audio.was_warm else "0",
        },
    )


@router.post("/stream")
async def stream_speech(request: Request, body: SynthesizeRequest) -> StreamingResponse:
    """Stream sentence-chunked real-time WAV audio frames over SSE for minimal TTFA."""
    svc = _get_tts(request)
    try:
        # Validate text and model readiness up front before opening SSE stream
        svc._preflight_synthesis(
            model_id=body.model_id,
            language=body.language,
            voice_id=body.voice_id,
            speed=body.speed,
            auto_download=False,
        )
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for event_name, payload in svc.stream_sentence_events(
                body.text,
                model_id=body.model_id,
                language=body.language,
                voice_id=body.voice_id,
                speed=body.speed,
                clean_markdown=body.clean_markdown,
            ):
                if await request.is_disconnected():
                    break
                yield format_sse_frame(event_name, payload)
        except TTSError as exc:
            err: dict[str, Any] = {"code": exc.code, "message": exc.message}
            if exc.install_hint:
                err["install_hint"] = exc.install_hint
            yield format_sse_frame("error", err)

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/stream-pcm")
async def stream_speech_pcm(request: Request, body: SynthesizeRequest) -> StreamingResponse:
    """True sub-sentence real-time raw PCM16 streaming (~130-220ms TTFA on Africa TTS)."""
    svc = _get_tts(request)
    cancel_ev = threading.Event()
    try:
        spec, eff_lang, sample_rate, pcm_iter = await svc.stream_pcm_realtime(
            body.text,
            model_id=body.model_id,
            language=body.language,
            voice_id=body.voice_id,
            speed=body.speed,
            clean_markdown=body.clean_markdown,
            cancel_event=cancel_ev,
        )
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc

    async def byte_generator() -> AsyncIterator[bytes]:
        try:
            async for chunk in pcm_iter:
                if await request.is_disconnected():
                    cancel_ev.set()
                    break
                yield chunk
        finally:
            cancel_ev.set()

    return StreamingResponse(
        byte_generator(),
        media_type="audio/pcm",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "X-TTS-Sample-Rate": str(sample_rate),
            "X-TTS-Channels": "1",
            "X-TTS-Format": "pcm_s16le",
            "X-TTS-Model": spec.id,
            "X-TTS-Language": eff_lang,
        },
    )


@openai_tts_router.post("/speech")
async def openai_speech(request: Request, body: OpenAISpeechRequest) -> Response:
    """OpenAI-compatible local `/v1/audio/speech` endpoint backed by the resident TTS worker."""
    try:
        audio = await _get_tts(request).synthesize_wav(
            body.input,
            model_id=body.model or None,
            language=body.language,
            voice_id=body.voice if body.voice and body.voice.startswith("voice_") else None,
            speed=body.speed,
            clean_markdown=False,
        )
    except TTSError as exc:
        raise _raise_tts_http(exc) from exc

    return Response(
        content=audio.wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-TTS-Model": audio.model_id,
            "X-TTS-Duration-S": str(audio.duration_seconds),
            "X-TTS-Processing-Ms": str(audio.processing_ms),
        },
    )
