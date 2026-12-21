"""Chat, conversations, runs, and health API routes (PLAN.md section 11)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse

from core import __version__
from core.agent.loop import RunManager
from core.config import Settings
from core.llm.ollama import OllamaClient, OllamaError
from core.schemas import (
    ActiveRunInfo,
    AddTodoRequest,
    CancelRunResponse,
    Conversation,
    ConversationDetail,
    CreateConversationRequest,
    HealthResponse,
    SendMessageRequest,
    TodoListResponse,
    UpdateConversationRequest,
    UpdateTodoRequest,
)
from core.store.repo import Repository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_repo(request: Request) -> Repository:
    return request.app.state.repo


def _get_ollama(request: Request) -> OllamaClient:
    return request.app.state.ollama


def _get_run_manager(request: Request) -> RunManager:
    return request.app.state.run_manager


def _derive_title(text: str) -> str:
    first_line = " ".join(text.strip().splitlines()).strip()
    lower = first_line.lower()
    for prefix in ("/search ", "/web ", "/archive ", "/memory ", "/mem ", "/media "):
        if lower.startswith(prefix):
            first_line = first_line[len(prefix) :].strip()
            break
    if len(first_line) <= 60:
        return first_line or "New Chat"
    return first_line[:57].rstrip() + "..."


async def _check_searxng_health(searxng_url: str | None) -> bool | None:
    cleaned = searxng_url.strip() if searxng_url else ""
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc:
        return False
    origin = f"{parsed.scheme}://{parsed.netloc}"
    is_local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    try:
        async with httpx.AsyncClient(
            trust_env=not is_local,
            timeout=httpx.Timeout(1.5),
        ) as client:
            resp = await client.get(f"{origin}/healthz")
            return resp.status_code == 200
    except Exception:
        return False


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Return Core, Ollama, and local SearXNG health and versions."""
    settings = _get_settings(request)
    ollama = _get_ollama(request)
    searxng_url = settings.searxng_url.strip() if settings.searxng_url else None

    ollama_task = asyncio.create_task(ollama.version())
    searxng_task = asyncio.create_task(_check_searxng_health(searxng_url))

    searxng_reachable = await searxng_task
    try:
        ollama_version = await ollama_task
        return HealthResponse(
            status="ok",
            core_version=__version__,
            ollama_reachable=True,
            ollama_url=settings.ollama_url,
            ollama_version=ollama_version,
            default_model=settings.default_model,
            searxng_url=searxng_url,
            searxng_reachable=searxng_reachable,
        )
    except OllamaError as exc:
        return HealthResponse(
            status="degraded",
            core_version=__version__,
            ollama_reachable=False,
            ollama_url=settings.ollama_url,
            ollama_version=None,
            default_model=settings.default_model,
            searxng_url=searxng_url,
            searxng_reachable=searxng_reachable,
            error=exc.message,
        )


@router.get("/conversations", response_model=list[Conversation])
async def list_conversations(
    request: Request,
    response: Response,
    q: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    include_archived: bool = Query(default=False),
) -> list[Conversation]:
    """List conversations with optional full-text and title search."""
    response.headers["Cache-Control"] = "no-store"
    repo = _get_repo(request)
    return await repo.list_conversations(
        q=q,
        limit=limit,
        offset=offset,
        include_archived=include_archived,
    )


@router.post(
    "/conversations",
    response_model=Conversation,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    request: Request,
    body: CreateConversationRequest | None = None,
) -> Conversation:
    """Create a new conversation."""
    repo = _get_repo(request)
    payload = body or CreateConversationRequest()
    preset_id = payload.preset_id or "default"
    preset = await repo.get_preset(preset_id)
    if preset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{preset_id}' not found",
        )
    conv = await repo.create_conversation(
        title=payload.title,
        preset_id=preset.id,
        incognito=payload.incognito,
    )
    logger.info(
        "Created conversation_id=%s preset_id=%s incognito=%s",
        conv.id,
        conv.preset_id,
        conv.incognito,
    )
    return conv


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    request: Request,
    response: Response,
    conversation_id: str,
) -> ConversationDetail:
    """Read a conversation, its full message history, and any active background run id."""
    response.headers["Cache-Control"] = "no-store"
    repo = _get_repo(request)
    run_manager = _get_run_manager(request)
    detail = await repo.get_conversation_detail(conversation_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    active = run_manager.get_active_run_for_conversation(conversation_id)
    if active is not None:
        detail = detail.model_copy(update={"active_run_id": active.run_id})
    return detail


@router.patch("/conversations/{conversation_id}", response_model=Conversation)
async def update_conversation(
    request: Request,
    conversation_id: str,
    body: UpdateConversationRequest,
) -> Conversation:
    """Rename, change preset, or archive a conversation."""
    repo = _get_repo(request)
    if body.preset_id is not None:
        preset = await repo.get_preset(body.preset_id)
        if preset is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Preset '{body.preset_id}' not found",
            )
    updated = await repo.update_conversation(
        conversation_id,
        title=body.title,
        preset_id=body.preset_id,
        archived=body.archived,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    return updated


@router.get("/conversations/{conversation_id}/todos", response_model=TodoListResponse)
async def get_conversation_todos(
    request: Request,
    response: Response,
    conversation_id: str,
) -> TodoListResponse:
    """List all persistent todo items for a conversation."""
    response.headers["Cache-Control"] = "no-store"
    repo = _get_repo(request)
    conv = await repo.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    items = await repo.list_todos(conversation_id)
    return TodoListResponse.from_items(conversation_id, items)


@router.post(
    "/conversations/{conversation_id}/todos",
    response_model=TodoListResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_conversation_todos(
    request: Request,
    conversation_id: str,
    body: AddTodoRequest,
) -> TodoListResponse:
    """Add one or more persistent todo items to a conversation."""
    repo = _get_repo(request)
    conv = await repo.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    raw_items = [body.items] if isinstance(body.items, str) else list(body.items)
    await repo.add_todos(
        conversation_id,
        raw_items,
        notes=body.notes,
        source=body.source,
    )
    items = await repo.list_todos(conversation_id)
    return TodoListResponse.from_items(conversation_id, items)


@router.patch(
    "/conversations/{conversation_id}/todos/{item_id}",
    response_model=TodoListResponse,
)
async def update_conversation_todo(
    request: Request,
    conversation_id: str,
    item_id: int,
    body: UpdateTodoRequest,
) -> TodoListResponse:
    """Update status, text, or notes of a single todo item by numeric ID."""
    repo = _get_repo(request)
    conv = await repo.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    _updated, _unchanged, not_found = await repo.update_todos(
        conversation_id,
        [item_id],
        status=body.status,
        done=body.done,
        text=body.text,
        notes=body.notes,
    )
    if not_found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Todo item #{item_id} not found",
        )
    items = await repo.list_todos(conversation_id)
    return TodoListResponse.from_items(conversation_id, items)


@router.delete(
    "/conversations/{conversation_id}/todos",
    response_model=TodoListResponse,
)
async def clear_conversation_todos(
    request: Request,
    conversation_id: str,
    completed_only: bool = Query(default=False),
) -> TodoListResponse:
    """Clear completed todos (or all todos) for a conversation."""
    repo = _get_repo(request)
    conv = await repo.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    await repo.clear_todos(conversation_id, completed_only=completed_only)
    items = await repo.list_todos(conversation_id)
    return TodoListResponse.from_items(conversation_id, items)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(request: Request, conversation_id: str) -> None:
    """Cancel any active run for this chat and permanently delete the conversation."""
    repo = _get_repo(request)
    run_manager = _get_run_manager(request)
    await run_manager.cancel_for_conversation(conversation_id)
    deleted = await repo.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    logger.info("Deleted conversation_id=%s", conversation_id)


@router.post(
    "/conversations/{conversation_id}/purge",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def purge_incognito_conversation(request: Request, conversation_id: str) -> None:
    """Beacon-friendly endpoint (`navigator.sendBeacon`) to wipe an incognito chat on close."""
    repo = _get_repo(request)
    run_manager = _get_run_manager(request)
    conv = await repo.get_conversation(conversation_id)
    if conv is None or not conv.incognito:
        return
    await run_manager.cancel_for_conversation(conversation_id)
    await repo.delete_conversation(conversation_id)
    logger.info("Purged incognito conversation_id=%s", conversation_id)


@router.post("/conversations/{conversation_id}/messages")
async def send_message(
    request: Request,
    conversation_id: str,
    body: SendMessageRequest,
) -> StreamingResponse:
    """Persist the user message, start an agent run, and stream SSE events."""
    repo = _get_repo(request)
    run_manager = _get_run_manager(request)

    conv = await repo.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )

    existing_run = run_manager.get_active_run_for_conversation(conversation_id)
    if existing_run is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Conversation '{conversation_id}' already has an active run "
                f"('{existing_run.run_id}'). Wait for it to finish or cancel it first."
            ),
        )

    preset_ref = body.preset or conv.preset_id
    preset = await repo.get_preset(preset_ref)
    if preset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{preset_ref}' not found",
        )

    parent_id = body.parent_id
    if parent_id is None:
        parent_id = await repo.get_latest_message_id(conversation_id)

    parts = body.resolved_parts()
    user_message = await repo.add_message(
        conversation_id=conversation_id,
        parent_id=parent_id,
        role="user",
        parts=parts,
    )

    if conv.title == "New Chat" and not conv.incognito:
        plain = user_message.plain_text()
        if plain:
            await repo.update_conversation(conversation_id, title=_derive_title(plain))

    run_id, event_stream = run_manager.start_run(
        conversation_id=conversation_id,
        user_message=user_message,
        preset=preset,
        model_override=body.model,
        system_prompt_override=body.system_prompt,
        options_override=body.options,
        think_override=body.think,
        incognito=conv.incognito,
    )

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for event in event_stream:
                yield event.to_sse()
        finally:
            # Detaches only this SSE subscriber; the background agent run completes and persists!
            await event_stream.aclose()

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Run-Id": run_id,
            "X-User-Message-Id": user_message.id,
        },
    )


@router.get("/runs/active", response_model=list[ActiveRunInfo])
async def list_active_runs(request: Request, response: Response) -> list[ActiveRunInfo]:
    """List all currently running or queued background agent runs across conversations."""
    response.headers["Cache-Control"] = "no-store"
    run_manager = _get_run_manager(request)
    return [
        ActiveRunInfo(
            run_id=r.run_id,
            conversation_id=r.conversation_id,
            status=r.status,  # type: ignore[arg-type]
            queue_position=r.queue_position,
            activity=r.last_activity,
        )
        for r in run_manager.list_active_runs()
    ]


@router.get("/runs/{run_id}/events")
async def subscribe_run_events(request: Request, run_id: str) -> StreamingResponse:
    """Attach to an active background run, replaying buffered events then streaming live."""
    run_manager = _get_run_manager(request)
    event_stream = run_manager.subscribe(run_id)
    if event_stream is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active run '{run_id}' not found",
        )

    async def sse_generator() -> AsyncIterator[str]:
        try:
            async for event in event_stream:
                yield event.to_sse()
        finally:
            await event_stream.aclose()

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Run-Id": run_id,
        },
    )


@router.post("/runs/{run_id}/cancel", response_model=CancelRunResponse)
async def cancel_run(request: Request, run_id: str) -> CancelRunResponse:
    """Stop an in-flight run and close its upstream Ollama stream."""
    run_manager = _get_run_manager(request)
    repo = _get_repo(request)

    cancelled = await run_manager.cancel(run_id)
    if cancelled:
        return CancelRunResponse(run_id=run_id, cancelled=True, status="cancelling")

    existing = await repo.get_run(run_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run '{run_id}' not found",
        )
    return CancelRunResponse(run_id=run_id, cancelled=False, status=existing.status)


@router.get("/runs/{run_id}/tasks")
async def get_run_tasks(request: Request, run_id: str) -> dict[str, object]:
    """Inspect the staged Task Queue for an active or recently completed run."""
    run_manager = _get_run_manager(request)
    tasks = run_manager.get_run_tasks(run_id)
    if tasks is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task queue for run '{run_id}' not found",
        )
    return {"run_id": run_id, "tasks": tasks}
