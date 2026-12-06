"""Model management API routes (PLAN.md section 11): list, ps, pull, delete, unload."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from core.agent.events import format_sse_frame
from core.llm.models import ModelManager
from core.llm.ollama import OllamaError
from core.schemas import (
    ModelActionResponse,
    ModelListResponse,
    PullModelRequest,
    RunningModelsResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/models", tags=["models"])


def _get_model_manager(request: Request) -> ModelManager:
    return request.app.state.model_manager


@router.get("", response_model=ModelListResponse)
async def list_models(request: Request) -> ModelListResponse:
    """List installed Ollama models with size, capabilities, context length, and loaded state."""
    manager = _get_model_manager(request)
    try:
        models = await manager.list_models()
        return ModelListResponse(models=models)
    except OllamaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/ps", response_model=RunningModelsResponse)
async def list_running_models(request: Request) -> RunningModelsResponse:
    """List models currently loaded in RAM/VRAM."""
    manager = _get_model_manager(request)
    try:
        running = await manager.list_running()
        return RunningModelsResponse(models=running)
    except OllamaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/pull")
async def pull_model(request: Request, body: PullModelRequest) -> StreamingResponse:
    """Pull a model from Ollama and stream progress as SSE events."""
    manager = _get_model_manager(request)
    logger.info("Pulling model=%s", body.name)

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for chunk in manager.pull_model(body.name, insecure=body.insecure):
                progress: dict[str, object] = {
                    "model": body.name,
                    "status": chunk.get("status", ""),
                }
                if "digest" in chunk:
                    progress["digest"] = chunk["digest"]
                if "total" in chunk:
                    progress["total"] = chunk["total"]
                if "completed" in chunk:
                    progress["completed"] = chunk["completed"]
                    total = chunk.get("total")
                    if isinstance(total, int) and total > 0:
                        progress["percent"] = round((chunk["completed"] / total) * 100, 1)
                yield format_sse_frame("pull.progress", progress)
            yield format_sse_frame("pull.done", {"model": body.name, "status": "success"})
        except OllamaError as exc:
            logger.warning("Model pull failed model=%s code=%s", body.name, exc.code)
            yield format_sse_frame(
                "error",
                {"code": exc.code, "message": exc.message},
            )

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/{name:path}/unload", response_model=ModelActionResponse)
async def unload_model(request: Request, name: str) -> ModelActionResponse:
    """Unload a model from RAM immediately (keep_alive=0)."""
    manager = _get_model_manager(request)
    logger.info("Unloading model=%s", name)
    try:
        result = await manager.unload_model(name)
        done_reason = str(result.get("done_reason") or "unloaded")
        return ModelActionResponse(name=name, status=done_reason)
    except OllamaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.delete("/{name:path}", response_model=ModelActionResponse)
async def delete_model(request: Request, name: str) -> ModelActionResponse:
    """Delete an installed model from Ollama."""
    manager = _get_model_manager(request)
    logger.info("Deleting model=%s", name)
    try:
        await manager.delete_model(name)
        return ModelActionResponse(name=name, status="deleted")
    except OllamaError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
