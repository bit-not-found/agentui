"""Ollama-style Local Voice Transcription (ASR) REST API + OpenAI-compatible /v1/audio."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from core.agent.events import format_sse_frame
from core.asr.base import (
    ASRError,
    ASRModelActionResponse,
    ASRModelStatus,
    ASRRuntimeStatusResponse,
    ASRStateResponse,
    CreateASRModelRequest,
    TranscribeResult,
    UpdateASRConfigRequest,
)
from core.asr.service import ASRService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/asr", tags=["asr"])
openai_audio_router = APIRouter(prefix="/v1/audio", tags=["openai-audio"])


def _get_asr(request: Request) -> ASRService:
    return request.app.state.asr_service


def _raise_asr_http(exc: ASRError) -> HTTPException:
    detail: dict[str, Any] = {
        "code": exc.code,
        "message": exc.message,
    }
    if exc.install_hint:
        detail["install_hint"] = exc.install_hint
    return HTTPException(status_code=exc.status_code, detail=detail)


@router.get("/models", response_model=ASRStateResponse)
async def list_asr_models(request: Request) -> ASRStateResponse:
    """List built-in and custom ASR models with local cache, RAM state, and active settings."""
    return _get_asr(request).get_state()


@router.get("/ps", response_model=ASRRuntimeStatusResponse)
async def list_running_asr_models(request: Request) -> ASRRuntimeStatusResponse:
    """List ASR models currently resident in RAM/VRAM, queue depth, and speed metrics."""
    return _get_asr(request).get_ps()


@router.patch("/config", response_model=ASRStateResponse)
async def update_asr_config(
    request: Request,
    body: UpdateASRConfigRequest,
) -> ASRStateResponse:
    """Select active ASR model, preferred language, or transcript mode."""
    try:
        return _get_asr(request).update_config(body)
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc


@router.post(
    "/models",
    response_model=ASRModelStatus,
    status_code=status.HTTP_201_CREATED,
)
async def register_asr_model(
    request: Request,
    body: CreateASRModelRequest,
) -> ASRModelStatus:
    """Register a custom modular ASR model (HuggingFace or OpenAI-compatible endpoint)."""
    try:
        return _get_asr(request).register_custom_model(body)
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc


@router.delete("/models/{model_id}", response_model=ASRModelActionResponse)
async def delete_asr_model(request: Request, model_id: str) -> ASRModelActionResponse:
    """Remove a user-registered custom ASR model."""
    try:
        await _get_asr(request).delete_custom_model(model_id)
        return ASRModelActionResponse(model_id=model_id, status="deleted")
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc


@router.post("/models/{model_id}/pull")
async def pull_asr_model(request: Request, model_id: str) -> StreamingResponse:
    """Download an ASR model locally with Ollama-style SSE progress events (non-blocking)."""
    svc = _get_asr(request)
    try:
        # Validate model existence up front before opening SSE stream
        svc._get_spec(model_id)
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for event_name, payload in svc.pull_model_stream(model_id, auto_load=True):
                yield format_sse_frame(event_name, payload)
        except ASRError as exc:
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


@router.post("/models/{model_id}/load", response_model=ASRModelStatus)
async def load_asr_model(
    request: Request,
    model_id: str,
    allow_download: bool = False,
) -> ASRModelStatus:
    """Load and warm a locally downloaded ASR model into resident RAM immediately."""
    try:
        return await _get_asr(request).load_model(model_id, allow_download=allow_download)
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc


@router.post("/models/{model_id}/unload", response_model=ASRModelActionResponse)
async def unload_asr_model(request: Request, model_id: str) -> ASRModelActionResponse:
    """Unload a resident ASR model from RAM/VRAM immediately."""
    try:
        svc = _get_asr(request)
        unloaded = await svc.unload_model(model_id)
        return ASRModelActionResponse(
            model_id=model_id,
            status="unloaded" if unloaded else "not_loaded",
        )
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc


@router.post("/transcribe", response_model=TranscribeResult)
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    model_id: str | None = Form(default=None),
    language: str | None = Form(default=None),
    transcript_mode: str | None = Form(default=None),
) -> TranscribeResult:
    """Transcribe an uploaded audio clip using the resident ASR worker queue."""
    audio_bytes = await file.read()
    try:
        return await _get_asr(request).transcribe_bytes(
            audio_bytes,
            filename=file.filename or "recording.webm",
            content_type=file.content_type,
            model_id=model_id,
            language=language,
            transcript_mode=transcript_mode,
        )
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc


@openai_audio_router.post("/transcriptions")
async def openai_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(default=None),
    language: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    transcript_mode: str | None = Form(default=None),
) -> Response:
    """OpenAI-compatible local `/v1/audio/transcriptions` endpoint backed by the resident ASR."""
    audio_bytes = await file.read()
    try:
        result = await _get_asr(request).transcribe_bytes(
            audio_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type,
            model_id=model or None,
            language=language,
            transcript_mode=transcript_mode,
        )
    except ASRError as exc:
        raise _raise_asr_http(exc) from exc

    fmt = (response_format or "json").strip().lower()
    if fmt == "text":
        return PlainTextResponse(result.text)
    if fmt == "verbose_json":
        return JSONResponse(
            {
                "task": "transcribe",
                "language": result.detected_language or result.language or "en",
                "duration": result.duration_seconds,
                "text": result.text,
                "model": result.model_id,
                "processing_ms": result.processing_ms,
                "queue_wait_ms": result.queue_wait_ms,
                "was_warm": result.was_warm,
            }
        )
    return JSONResponse({"text": result.text})
