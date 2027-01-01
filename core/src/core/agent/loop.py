"""Two-loop Agent Run Engine with Task Queue Management, stall watchdogs, and rescue fallback.

Features:
- Single active generation lock with queued notification (T480 CPU rule)
- Explicit per-run `RunTaskQueue` (`research_step`, `tool_execution`, `context_compact`,
  `draft_answer`, `rescue_fallback`) with live SSE status updates and `/api/runs/{id}/tasks`
- Smart Loop 1 context compaction so multi-step prompts never overflow `num_ctx=4096`
- Live prefill heartbeats + first-token & inter-chunk stall watchdogs so CPU runs never hang
- Loop 2 dedicated synthesis pass (`tools=None`) + deterministic grounded rescue fallback
  guaranteeing the user ALWAYS receives a complete formatted answer after research
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx

from core.agent.approvals import ApprovalManager
from core.agent.completion import (
    build_continue_partial_messages,
    build_draft_from_thinking_messages,
    compute_continuation_delta,
    detect_incomplete_answer,
)
from core.agent.council_pipeline import (
    Stage1ResearchResult,
    build_council_pass_payload,
    build_pass1_draft_messages,
    build_pass2_audit_messages,
    parse_pass2_audit,
    parse_stage1_research_result,
)
from core.agent.events import RunEvent
from core.agent.history import prepare_conversation_history, strip_think_blocks
from core.agent.orchestrator import (
    OrchestratorPlan,
    build_orchestrator_messages,
    build_orchestrator_payload,
    parse_orchestrator_plan,
)
from core.agent.prompts import (
    build_council_chairperson_prompt,
    build_synthesis_system_prompt,
    build_system_prompt,
    format_turn_memory_context,
)
from core.agent.query_rewriter import (
    build_query_rewriter_messages,
    build_query_rewriter_payload,
    parse_rewritten_queries,
    rewrite_queries_deterministic,
)
from core.agent.resources import ModelRuntimeProfile, build_model_runtime_profile
from core.agent.router import ProactiveCall, route_user_turn
from core.agent.task_queue import AgentTask, RunTaskQueue, run_heartbeat_loop
from core.config import Settings
from core.files.storage import FileStore, format_size_bytes
from core.llm.adapter import (
    ModelCapabilities,
    ParsedToolCall,
    build_chat_payload,
    messages_to_ollama,
    parse_chat_chunk,
)
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient, OllamaError
from core.memory.slots import MemorillaReadout
from core.memory.store import (
    MemoryStore,
    is_memory_overview_query,
)
from core.rag.query_analyzer import (
    get_datetime_context,
    inject_comparison_year,
    sanitize_search_query,
)
from core.rag.sources import SourceRegistry, normalize_source_url, strip_url_query_params
from core.schemas import (
    AgentStagePart,
    CitationPart,
    FilePart,
    MediaPart,
    Message,
    MessagePart,
    Preset,
    RunOptions,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    UsageInfo,
)
from core.skills.runtime import SkillRegistry
from core.store.repo import Repository
from core.tools.base import ToolContext, ToolResult
from core.tools.media_curator import extract_recommended_entries_from_prose
from core.tools.registry import ToolRegistry
from core.tools.todo import format_todo_list

logger = logging.getLogger(__name__)


class _StepStallTimeout(Exception):
    """Raised when Ollama stalls past the first-token or inter-chunk watchdog."""

    def __init__(self, phase: str, timeout_seconds: float) -> None:
        super().__init__(f"Model stalled during {phase} after {timeout_seconds:.1f}s")
        self.phase = phase
        self.timeout_seconds = timeout_seconds


@dataclass
class _StreamedStepResult:
    text: str
    thinking: str
    tool_calls: list[ParsedToolCall]
    usage: UsageInfo | None
    streamed_visible: bool = False
    done_reason: str | None = None


_UNFULFILLED_SEARCH_TEXT_RE = re.compile(
    r"\b("
    r"(?:i'?ll|i\s+will|let\s+me|going\s+to)\s+"
    r"(?:search|look\s+up|check\s+online|fetch|gather|find|query|start\s+with\s+the\s+search)"
    r"|searching\s+(?:the\s+web|online|for\s+the\s+latest)"
    r"|let\s+me\s+start\s+with\s+(?:the\s+)?search"
    r")\b",
    re.IGNORECASE,
)

_UNFULFILLED_SEARCH_THINK_RE = re.compile(
    r"\b("
    r"let\s+me\s+start\s+with\s+the\s+search"
    r"|perform\s+a\s+(?:comprehensive\s+)?(?:live\s+)?web\s+search"
    r"|call\s+(?:the\s+)?`?web_search`?"
    r"|use\s+(?:the\s+)?`?web_search`?\s+tool"
    r"|i'?ll\s+search\s+for"
    r")\b",
    re.IGNORECASE,
)


_PERSONAL_OR_MEMORY_REF_RE = re.compile(
    r"(?:^/(?:archive|memory|mem)\b|"
    r"\b(?:my\s+(?:laptop|setup|pc|computer|machine|project|app|code|harness|system|agent|"
    r"workflow|notes|archive|memory|history|name|environment|goal|hardware|stack|config)|"
    r"about\s+me|who\s+am\s+i|am\s+i\s+(?:running|using|living|working)|"
    r"do\s+i\s+(?:live|use|run|have|own|work)|did\s+i\b|do\s+you\s+remember|"
    r"what\s+did\s+we|we\s+discussed|archived|offline\s+archive|saved\s+pages?|"
    r"memory_search|past\s+chats?|"
    r"based\s+on\s+(?:my|our)\s+(?:previous|past|earlier|memory|archive))\b)",
    re.IGNORECASE,
)

_STANDALONE_CREATIVE_OR_GUIDE_RE = re.compile(
    r"^\s*(?:"
    r"(?:write|draft|compose|create|generate|craft)\s+(?:a|an|me\s+a|me\s+an|\d+)?"
    r"[\s\w-]{0,36}\b(?:product\s+description|description|tagline|slogan|copy|ad\s+copy|"
    r"poem|haiku|story|short\s+story|email|letter|cover\s+letter|joke|riddle|essay|"
    r"blog\s+post|article|script|speech|pitch|bio|caption|dialogue|lyrics|"
    r"python|javascript|typescript|rust|go|bash|sql|html|css|regex|function|class|code)\b"
    r"|(?:rewrite|rephrase|proofread|paraphrase|shorten|polish|format|translate|"
    r"refactor|debug|convert|brainstorm)\b"
    r"|where\s+should\s+i\s+start\b"
    r"|how\s+(?:do|can|should)\s+i\s+(?:get\s+started|start\s+learning|learn|begin)\b"
    r"|explain\s+(?:how|what|why|the\s+difference)\b"
    r")",
    re.IGNORECASE,
)


def _is_unfulfilled_search_stub(text: str, thinking: str = "") -> bool:
    """Detect when Stage 1 announces a search without emitting a tool call."""
    cleaned = " ".join(text.split()).strip()
    if len(cleaned) > 450:
        return False
    if cleaned and _UNFULFILLED_SEARCH_TEXT_RE.search(cleaned):
        return True
    return bool(
        len(cleaned) <= 220
        and thinking
        and _UNFULFILLED_SEARCH_THINK_RE.search(thinking)
        and (not cleaned or len(cleaned.split()) <= 28)
    )


class _ThinkTagSplitter:
    """Route literal `<think>...</think>` tags inside `content` into the thinking channel.

    Some local thinking GGUFs emit inline `<think>...</think>` inside `message.content`.
    This streaming state machine strips those tags from visible output and routes their body
    to `thinking.delta` so reasoning NEVER leaks into the user's answer.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """Consume a text delta and return `(visible_text, thinking_text)`."""
        self._buf += chunk
        vis: list[str] = []
        thk: list[str] = []
        while self._buf:
            if self._in_think:
                idx = self._buf.find(self._CLOSE)
                if idx != -1:
                    thk.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._CLOSE) :]
                    self._in_think = False
                else:
                    keep = len(self._CLOSE) - 1
                    if len(self._buf) > keep:
                        thk.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    break
            else:
                idx = self._buf.find(self._OPEN)
                if idx != -1:
                    vis.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._OPEN) :]
                    self._in_think = True
                else:
                    # Only buffer trailing chars if they could be a partial `<think>` prefix!
                    lt_idx = self._buf.rfind("<")
                    if lt_idx != -1 and self._OPEN.startswith(self._buf[lt_idx:]):
                        if lt_idx > 0:
                            vis.append(self._buf[:lt_idx])
                            self._buf = self._buf[lt_idx:]
                    else:
                        vis.append(self._buf)
                        self._buf = ""
                    break
        return "".join(vis), "".join(thk)

    def flush(self) -> tuple[str, str]:
        rem = self._buf
        self._buf = ""
        if not rem:
            return "", ""
        return ("", rem) if self._in_think else (rem, "")


@dataclass
class ActiveRun:
    """In-flight background run state with multi-subscriber SSE replay and clean cancellation."""

    run_id: str
    conversation_id: str
    incognito: bool = False
    model: str = ""
    num_ctx: int = 4096
    think_override: bool | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    upstream_response: httpx.Response | None = None
    task_queue: RunTaskQueue | None = None
    status: str = "running"
    queue_position: int = 0
    last_activity: str = "Starting…"
    events_log: list[RunEvent] = field(default_factory=list)
    subscribers: set[asyncio.Queue[RunEvent | None]] = field(default_factory=set)
    finished: bool = False

    def publish(self, event: RunEvent) -> None:
        if event.event == "tool.status":
            desc = str(event.data.get("description") or "").strip()
            if desc:
                self.last_activity = desc[:100]
        elif event.event == "tool.call":
            tname = str(event.data.get("name") or "tool")
            self.last_activity = f"Running {tname}…"
        elif event.event == "message.delta":
            self.last_activity = "Streaming response…"
        elif event.event == "thinking.delta":
            self.last_activity = "Thinking…"
        elif event.event == "approval.request":
            tname = str(event.data.get("tool") or "tool")
            self.last_activity = f"Waiting approval: {tname}"
        self.events_log.append(event)
        for q in list(self.subscribers):
            q.put_nowait(event)

    def finish_stream(self) -> None:
        self.finished = True
        for q in list(self.subscribers):
            q.put_nowait(None)
        self.subscribers.clear()

    def attach_subscriber(self) -> tuple[list[RunEvent], asyncio.Queue[RunEvent | None] | None]:
        snapshot = list(self.events_log)
        if self.finished:
            return snapshot, None
        q: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        self.subscribers.add(q)
        return snapshot, q

    def detach_subscriber(self, q: asyncio.Queue[RunEvent | None]) -> None:
        self.subscribers.discard(q)

    async def close_upstream(self) -> None:
        resp = self.upstream_response
        self.upstream_response = None
        if resp is not None:
            try:
                await resp.aclose()
            except Exception:
                logger.debug("Ignored error closing upstream stream for run_id=%s", self.run_id)


class RunManager:
    """Coordinates parallel background agent runs, Task Queues, SSE replay, and cancellation."""

    def __init__(
        self,
        *,
        settings: Settings,
        repo: Repository,
        ollama: OllamaClient,
        model_manager: ModelManager,
        registry: ToolRegistry,
        approvals: ApprovalManager,
        memory_store: MemoryStore | None = None,
        skill_registry: SkillRegistry | None = None,
        file_store: FileStore | None = None,
        asr_service: Any | None = None,
        tts_service: Any | None = None,
    ) -> None:
        self._settings = settings
        self._repo = repo
        self._ollama = ollama
        self._model_manager = model_manager
        self._registry = registry
        self._approvals = approvals
        self._memory_store = memory_store
        self._skill_registry = skill_registry
        self._file_store = file_store
        self._asr_service = asr_service
        self._tts_service = tts_service
        self._last_ollama_model: str | None = None
        self._max_llm_slots = max(1, settings.max_concurrent_llm_requests)
        self._llm_active_runs: set[str] = set()
        self._llm_waiters: list[tuple[ActiveRun, asyncio.Event]] = []
        self._active_runs: dict[str, ActiveRun] = {}
        self._recent_task_snapshots: OrderedDict[str, list[dict[str, object]]] = OrderedDict()

    def get_active_run(self, run_id: str) -> ActiveRun | None:
        return self._active_runs.get(run_id)

    def get_active_run_for_conversation(self, conversation_id: str) -> ActiveRun | None:
        for run in self._active_runs.values():
            if run.conversation_id == conversation_id and not run.finished:
                return run
        return None

    def list_active_runs(self, *, include_incognito: bool = False) -> list[ActiveRun]:
        return [
            r
            for r in self._active_runs.values()
            if not r.finished and (include_incognito or not r.incognito)
        ]

    def get_run_tasks(self, run_id: str) -> list[dict[str, object]] | None:
        """Return live or recently completed tasks for a run."""
        active = self._active_runs.get(run_id)
        if active is not None and active.task_queue is not None:
            return active.task_queue.snapshot()
        return self._recent_task_snapshots.get(run_id)

    def _remember_tasks(self, run_id: str, snapshot: list[dict[str, object]]) -> None:
        self._recent_task_snapshots[run_id] = snapshot
        while len(self._recent_task_snapshots) > 50:
            self._recent_task_snapshots.popitem(last=False)

    async def cancel(self, run_id: str) -> bool:
        """Cancel an active run and immediately close its upstream Ollama stream."""
        active = self._active_runs.get(run_id)
        if active is None:
            return False

        logger.info("Cancelling run_id=%s conversation_id=%s", run_id, active.conversation_id)
        active.cancel_event.set()
        active.status = "cancelled"
        self._approvals.cancel_for_run(run_id)
        await active.close_upstream()
        if active.task is not None and not active.task.done():
            active.task.cancel()
        return True

    async def cancel_for_conversation(self, conversation_id: str) -> None:
        """Cancel any active run(s) belonging to a conversation (e.g. before manual delete)."""
        matching = [
            r.run_id for r in self._active_runs.values() if r.conversation_id == conversation_id
        ]
        for rid in matching:
            await self.cancel(rid)

    async def cancel_all(self) -> None:
        """Cancel all active runs during server shutdown."""
        run_ids = list(self._active_runs.keys())
        for run_id in run_ids:
            await self.cancel(run_id)
        tasks = [r.task for r in self._active_runs.values() if r.task is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _make_subscriber_stream(self, active: ActiveRun) -> AsyncIterator[RunEvent]:
        """Create an SSE event iterator that replays buffered events then streams live.

        Disconnecting the client detaches ONLY this subscriber; the background run
        continues to completion and persists its result to SQLite!
        """
        backlog, sub_queue = active.attach_subscriber()

        async def _stream() -> AsyncIterator[RunEvent]:
            try:
                for ev in backlog:
                    yield ev
                if sub_queue is None:
                    return
                while True:
                    event = await sub_queue.get()
                    if event is None:
                        break
                    yield event
            finally:
                if sub_queue is not None:
                    active.detach_subscriber(sub_queue)

        return _stream()

    def subscribe(self, run_id: str) -> AsyncIterator[RunEvent] | None:
        """Attach a new SSE listener (with full replay) to an active background run."""
        active = self._active_runs.get(run_id)
        if active is None:
            return None
        return self._make_subscriber_stream(active)

    def start_run(
        self,
        *,
        conversation_id: str,
        user_message: Message,
        preset: Preset,
        model_override: str | None = None,
        system_prompt_override: str | None = None,
        options_override: RunOptions | None = None,
        think_override: bool | None = None,
        incognito: bool = False,
    ) -> tuple[str, AsyncIterator[RunEvent]]:
        """Spawn a detached background run task and return `(run_id, event_stream)`."""
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        active = ActiveRun(
            run_id=run_id,
            conversation_id=conversation_id,
            incognito=incognito,
        )
        self._active_runs[run_id] = active
        stream = self._make_subscriber_stream(active)

        active.task = asyncio.create_task(
            self._execute_run(
                active=active,
                user_message=user_message,
                preset=preset,
                model_override=model_override,
                system_prompt_override=system_prompt_override,
                options_override=options_override,
                think_override=think_override,
            ),
            name=f"agent-run-{run_id}",
        )
        return run_id, stream

    def _llm_slots_busy(self) -> bool:
        return len(self._llm_active_runs) >= self._max_llm_slots or bool(self._llm_waiters)

    def _notify_llm_queue_positions(self) -> None:
        """Update queue_position (1-based) on all waiting runs and publish live queue events."""
        for idx, (waiter, _ev) in enumerate(self._llm_waiters, start=1):
            if waiter.queue_position != idx:
                waiter.queue_position = idx
                waiter.publish(
                    RunEvent.tool_status(
                        id="queue:llm",
                        description=(f"Queued (#{idx}) — waiting for active model turn to finish…"),
                        done=False,
                    )
                )

    def _grant_next_llm_waiters(self) -> None:
        """Promote queued FIFO waiters into free LLM slots."""
        while len(self._llm_active_runs) < self._max_llm_slots and self._llm_waiters:
            next_active, next_event = self._llm_waiters.pop(0)
            if next_active.cancel_event.is_set() or next_active.finished:
                next_active.queue_position = 0
                continue
            self._llm_active_runs.add(next_active.run_id)
            next_active.queue_position = 0
            next_event.set()
        self._notify_llm_queue_positions()

    async def _acquire_llm_slot(self, active: ActiveRun) -> bool:
        """Acquire an Ollama LLM concurrency slot in strict FIFO order.

        Tool/web/memory steps run in parallel across chats without waiting here; only
        the CPU-bound Ollama generation step queues cleanly so queued chats never
        starve or falsely hit the first-token prefill timeout.
        """
        if active.cancel_event.is_set():
            return False

        if len(self._llm_active_runs) < self._max_llm_slots and not self._llm_waiters:
            self._llm_active_runs.add(active.run_id)
            active.queue_position = 0
            return True

        slot_event = asyncio.Event()
        waiter_entry = (active, slot_event)
        self._llm_waiters.append(waiter_entry)
        self._notify_llm_queue_positions()

        wait_task = asyncio.create_task(slot_event.wait())
        cancel_task = asyncio.create_task(active.cancel_event.wait())
        try:
            done, pending = await asyncio.wait(
                {wait_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

            if active.cancel_event.is_set():
                if waiter_entry in self._llm_waiters:
                    self._llm_waiters.remove(waiter_entry)
                active.queue_position = 0
                if active.run_id in self._llm_active_runs:
                    self._llm_active_runs.discard(active.run_id)
                    self._grant_next_llm_waiters()
                else:
                    self._notify_llm_queue_positions()
                return False

            # Slot granted!
            active.queue_position = 0
            active.publish(
                RunEvent.tool_status(
                    id="queue:llm",
                    description="Model slot ready — starting generation…",
                    done=True,
                )
            )
            return True
        except asyncio.CancelledError:
            wait_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(wait_task, cancel_task, return_exceptions=True)
            if waiter_entry in self._llm_waiters:
                self._llm_waiters.remove(waiter_entry)
            active.queue_position = 0
            if active.run_id in self._llm_active_runs:
                self._llm_active_runs.discard(active.run_id)
                self._grant_next_llm_waiters()
            else:
                self._notify_llm_queue_positions()
            raise

    def _release_llm_slot(self, active: ActiveRun) -> None:
        """Release an acquired LLM slot and immediately wake the next FIFO waiter."""
        if active.run_id in self._llm_active_runs:
            self._llm_active_runs.discard(active.run_id)
        active.queue_position = 0
        self._grant_next_llm_waiters()

    async def _prepare_memory_for_llm(
        self,
        *,
        model: str,
        profile: ModelRuntimeProfile,
        emit: Callable[[RunEvent], Any],
    ) -> None:
        """Prevent swap thrashing when switching LLMs or running larger models alongside voice.

        1. If the user switched to a different Ollama model, unload the previous Ollama model
           immediately (`keep_alive: 0`) so two LLMs never coexist in RAM.
        2. When RAM is tight or running a bigger model (`>=3B`), cooperatively unload idle
           PyTorch ASR/TTS models (idle >= 30s and not busy) so Ollama gets clean RAM.
        """
        prev = self._last_ollama_model
        if self._settings.auto_unload_previous_model and prev and prev != model:
            try:
                await self._ollama.unload(prev)
                logger.info(
                    "Unloaded previous Ollama model=%s before loading model=%s", prev, model
                )
                await emit(
                    RunEvent.tool_status(
                        id="memory:model_switch",
                        description=f"Freed RAM from {prev} before loading {model}",
                        done=True,
                    )
                )
            except Exception as exc:
                logger.debug("Skipped unload of previous model=%s (%s)", prev, type(exc).__name__)
        self._last_ollama_model = model

        if profile.should_shed_voice_ram:
            freed_voice: list[str] = []
            if self._asr_service is not None:
                with contextlib.suppress(Exception):
                    freed_voice.extend(
                        await self._asr_service.unload_if_idle(min_idle_seconds=30.0)
                    )
            if self._tts_service is not None:
                with contextlib.suppress(Exception):
                    freed_voice.extend(
                        await self._tts_service.unload_if_idle(min_idle_seconds=30.0)
                    )
            if freed_voice:
                logger.info(
                    "Cooperatively shed idle voice models=%s before LLM model=%s (avail_ram=%sMB)",
                    freed_voice,
                    model,
                    profile.available_ram_mb,
                )

    def _merge_options(
        self,
        preset: Preset,
        override: RunOptions | None,
    ) -> RunOptions:
        base_data = preset.config.options.model_dump(exclude_none=True)
        if override is not None:
            base_data.update(override.model_dump(exclude_none=True))
        return RunOptions.model_validate(base_data)

    async def _stream_llm_step(
        self,
        *,
        active: ActiveRun,
        payload: dict[str, Any],
        emit: Callable[[RunEvent], Any],
        task_queue: RunTaskQueue,
        current_task: AgentTask,
        heartbeat_label: str,
        first_token_timeout: float | None = None,
        chunk_timeout: float | None = None,
        text_sink: list[str],
        thinking_sink: list[str],
        buffer_pre_tool: bool = False,
        max_thinking_chars: int = 0,
        existing_text_for_seam: str | None = None,
    ) -> _StreamedStepResult:
        """Stream one Ollama chat step with FIFO queueing, prefill heartbeat, and watchdogs."""
        ft_timeout = first_token_timeout or self._settings.llm_first_token_timeout_seconds
        ch_timeout = chunk_timeout or self._settings.llm_chunk_timeout_seconds
        hb_interval = self._settings.llm_heartbeat_interval_seconds

        # Acquire FIFO LLM slot FIRST so queue wait time NEVER eats into the prefill timeout
        # or emits misleading "Drafting on CPU (Ns)" heartbeats while still queued!
        slot_acquired = await self._acquire_llm_slot(active)
        if not slot_acquired or active.cancel_event.is_set():
            raise asyncio.CancelledError()

        first_chunk_event = asyncio.Event()
        heartbeat_task = asyncio.create_task(
            run_heartbeat_loop(
                task_queue,
                current_task,
                stop_event=first_chunk_event,
                interval_seconds=hb_interval,
                label=heartbeat_label,
            )
        )

        collected_calls: list[ParsedToolCall] = []
        final_usage: UsageInfo | None = None
        final_done_reason: str | None = None
        received_any = False
        tag_splitter = _ThinkTagSplitter()
        pending_vis: list[str] = []
        streamed_visible = False
        thinking_chars_count = 0
        seam_buf: list[str] = []
        seam_resolved = existing_text_for_seam is None

        async def _emit_visible_delta(chunk_text: str) -> None:
            nonlocal streamed_visible, seam_resolved
            if not chunk_text:
                return
            if not seam_resolved:
                seam_buf.append(chunk_text)
                if sum(len(s) for s in seam_buf) >= 90:
                    cleaned = compute_continuation_delta(
                        existing_text_for_seam or "",
                        "".join(seam_buf),
                    )
                    seam_buf.clear()
                    seam_resolved = True
                    if cleaned:
                        text_sink.append(cleaned)
                        streamed_visible = True
                        await emit(RunEvent.message_delta(cleaned))
                return
            text_sink.append(chunk_text)
            if not buffer_pre_tool or streamed_visible:
                streamed_visible = True
                await emit(RunEvent.message_delta(chunk_text))
                return
            pending_vis.append(chunk_text)
            if not collected_calls:
                buffered = "".join(pending_vis)
                if len(buffered) >= 180 and not _is_unfulfilled_search_stub(
                    buffered, "".join(thinking_sink)
                ):
                    pending_vis.clear()
                    streamed_visible = True
                    await emit(RunEvent.message_delta(buffered))

        async def _flush_seam_if_needed() -> None:
            nonlocal streamed_visible, seam_resolved
            if seam_resolved:
                return
            seam_resolved = True
            if not seam_buf:
                return
            cleaned = compute_continuation_delta(
                existing_text_for_seam or "",
                "".join(seam_buf),
            )
            seam_buf.clear()
            if cleaned:
                text_sink.append(cleaned)
                streamed_visible = True
                await emit(RunEvent.message_delta(cleaned))

        def _on_response_open(resp: httpx.Response) -> None:
            active.upstream_response = resp

        stream_gen = self._ollama.chat_stream(payload, on_response_open=_on_response_open)
        stream_iter = stream_gen.__aiter__()
        try:
            while True:
                if active.cancel_event.is_set():
                    await active.close_upstream()
                    raise asyncio.CancelledError()

                wait_limit = ch_timeout if received_any else ft_timeout
                try:
                    raw_chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=wait_limit)
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    await active.close_upstream()
                    phase = "generation" if received_any else "prompt prefill"
                    raise _StepStallTimeout(phase, wait_limit) from exc

                if not received_any:
                    received_any = True
                    first_chunk_event.set()

                if active.cancel_event.is_set():
                    await active.close_upstream()
                    raise asyncio.CancelledError()

                parsed = parse_chat_chunk(raw_chunk)
                if parsed.error:
                    raise OllamaError(parsed.error, status_code=400, code="ollama_error")

                if parsed.thinking_delta:
                    thinking_sink.append(parsed.thinking_delta)
                    thinking_chars_count += len(parsed.thinking_delta)
                    await emit(RunEvent.thinking_delta(parsed.thinking_delta))

                if parsed.text_delta:
                    vis_delta, inline_think = tag_splitter.feed(parsed.text_delta)
                    if inline_think:
                        thinking_sink.append(inline_think)
                        thinking_chars_count += len(inline_think)
                        await emit(RunEvent.thinking_delta(inline_think))
                    if vis_delta:
                        await _emit_visible_delta(vis_delta)

                if parsed.tool_calls:
                    for call in parsed.tool_calls:
                        collected_calls.append(call)
                        await emit(
                            RunEvent.tool_call(
                                id=call.id,
                                name=call.name,
                                arguments=call.arguments,
                            )
                        )

                # Thinking-budget guardrail: stop runaway hidden monologue before it eats
                # the entire token budget so the continuation pass can draft the full answer!
                if (
                    max_thinking_chars > 0
                    and thinking_chars_count >= max_thinking_chars
                    and not text_sink
                    and not seam_buf
                    and not collected_calls
                    and not parsed.done
                ):
                    final_done_reason = "thinking_budget"
                    await active.close_upstream()
                    break

                if parsed.done:
                    if parsed.done_reason is not None:
                        final_done_reason = parsed.done_reason
                    tail_vis, tail_think = tag_splitter.flush()
                    if tail_think:
                        thinking_sink.append(tail_think)
                        await emit(RunEvent.thinking_delta(tail_think))
                    if tail_vis:
                        await _emit_visible_delta(tail_vis)
                    await _flush_seam_if_needed()
                    if parsed.usage is not None:
                        final_usage = parsed.usage
                        await emit(RunEvent.usage(final_usage))

            tail_vis, tail_think = tag_splitter.flush()
            if tail_think:
                thinking_sink.append(tail_think)
                await emit(RunEvent.thinking_delta(tail_think))
            if tail_vis:
                await _emit_visible_delta(tail_vis)
            await _flush_seam_if_needed()
        finally:
            first_chunk_event.set()
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
            await active.close_upstream()
            await stream_gen.aclose()
            self._release_llm_slot(active)

        return _StreamedStepResult(
            text="".join(text_sink),
            thinking="".join(thinking_sink),
            tool_calls=collected_calls,
            usage=final_usage,
            streamed_visible=streamed_visible,
            done_reason=final_done_reason,
        )

    async def _complete_if_truncated(
        self,
        *,
        active: ActiveRun,
        model: str,
        caps: ModelCapabilities,
        base_messages: list[dict[str, Any]],
        initial_text: str,
        initial_thinking: str,
        initial_done_reason: str | None,
        initial_usage: UsageInfo | None,
        already_streamed_visible: bool,
        options: RunOptions,
        effective_num_ctx: int,
        runtime_profile: ModelRuntimeProfile,
        emit: Callable[[RunEvent], Any],
        task_queue: RunTaskQueue,
    ) -> tuple[str, str, UsageInfo | None, bool]:
        """Seamlessly finish truncated or thinking-exhausted answers into the same message."""
        max_cont = self._settings.max_auto_continuations
        text = initial_text
        thinking = initial_thinking
        done_reason = initial_done_reason
        latest_usage = initial_usage
        streamed_visible = already_streamed_visible

        if max_cont <= 0 or active.cancel_event.is_set():
            return text, thinking, latest_usage, streamed_visible

        initial_check = detect_incomplete_answer(
            text,
            thinking=thinking,
            done_reason=done_reason,
        )
        if not initial_check.incomplete:
            return text, thinking, latest_usage, streamed_visible

        # Flush any buffered partial visible text before streaming the continuation seam
        if text.strip() and not streamed_visible:
            await emit(RunEvent.message_delta(text))
            streamed_visible = True

        cont_think: bool | None = (
            False if (caps.supports_thinking and False in caps.thinking_values) else None
        )
        cont_num_predict = (
            min(options.num_predict, 2048) if options.num_predict is not None else 2048
        )
        cont_options = options.model_copy(update={"num_predict": cont_num_predict})

        for attempt in range(1, max_cont + 1):
            if active.cancel_event.is_set():
                break
            check = detect_incomplete_answer(
                text,
                thinking=thinking,
                done_reason=done_reason,
            )
            if not check.incomplete:
                break

            logger.info(
                "Auto-continuing incomplete answer run_id=%s attempt=%d/%d reason=%s mode=%s "
                "existing_chars=%d",
                active.run_id,
                attempt,
                max_cont,
                check.reason,
                check.mode,
                len(text),
            )
            cont_task = task_queue.enqueue(
                kind="continue_answer",
                title=(
                    "Draft final answer from plan"
                    if check.mode == "draft_from_thinking"
                    else f"Continue incomplete answer ({attempt}/{max_cont})"
                ),
            )
            status_desc = (
                "Plan complete — writing full answer…"
                if check.mode == "draft_from_thinking"
                else f"Continuing answer to finish remaining sections ({attempt}/{max_cont})…"
            )
            await task_queue.start(cont_task, detail=status_desc)
            await emit(
                RunEvent.tool_status(
                    id="completion:continue",
                    description=status_desc,
                    done=False,
                )
            )

            if check.mode == "draft_from_thinking":
                cont_messages = build_draft_from_thinking_messages(
                    base_messages=base_messages,
                    thinking_plan=thinking,
                    planned_sections=check.planned_sections,
                )
                seam_existing: str | None = None
            else:
                cont_messages = build_continue_partial_messages(
                    base_messages=base_messages,
                    partial_text=text,
                    planned_sections=check.planned_sections,
                )
                seam_existing = text

            cont_payload = build_chat_payload(
                model=model,
                messages=cont_messages,
                tools=None,
                options=cont_options,
                default_num_ctx=effective_num_ctx,
                default_keep_alive=self._settings.default_keep_alive,
                think=cont_think,
                caps=caps,
                stream=True,
            )
            cont_text_sink: list[str] = []
            cont_think_sink: list[str] = []
            try:
                cont_res = await self._stream_llm_step(
                    active=active,
                    payload=cont_payload,
                    emit=emit,
                    task_queue=task_queue,
                    current_task=cont_task,
                    heartbeat_label="Continuing answer on CPU",
                    first_token_timeout=runtime_profile.first_token_timeout_seconds,
                    chunk_timeout=runtime_profile.chunk_timeout_seconds,
                    text_sink=cont_text_sink,
                    thinking_sink=cont_think_sink,
                    buffer_pre_tool=False,
                    max_thinking_chars=(
                        0 if cont_think is False else self._settings.max_thinking_chars
                    ),
                    existing_text_for_seam=seam_existing,
                )
            except (_StepStallTimeout, OllamaError) as exc:
                await task_queue.finish(cont_task, status="failed", detail=str(exc))
                logger.warning(
                    "Auto-continuation stopped run_id=%s attempt=%d (%s)",
                    active.run_id,
                    attempt,
                    exc,
                )
                break

            if cont_res.usage is not None:
                latest_usage = cont_res.usage
            if cont_res.thinking:
                thinking = (
                    f"{thinking}\n{cont_res.thinking}".strip() if thinking else cont_res.thinking
                )
            if cont_res.streamed_visible:
                streamed_visible = True

            new_delta = cont_res.text
            done_reason = cont_res.done_reason
            if not new_delta.strip():
                await task_queue.finish(cont_task, status="done", detail="No additional text")
                break

            text = f"{text}{new_delta}"
            await task_queue.finish(
                cont_task,
                status="done",
                detail=f"Added {len(new_delta)} chars",
            )

        await emit(
            RunEvent.tool_status(
                id="completion:continue",
                description="Completed full answer.",
                done=True,
            )
        )
        return text, thinking, latest_usage, streamed_visible

    async def _run_orchestrator_pass(
        self,
        *,
        active: ActiveRun,
        model: str,
        effective_num_ctx: int,
        think_override: bool | None,
        user_question: str,
        all_tools: list[Any],
        memory_context: str,
        recent_turn_hint: str,
        emit: Callable[[RunEvent], Any],
        task_queue: RunTaskQueue,
    ) -> tuple[OrchestratorPlan | None, int, str]:
        """Run a short abstracted-thinking orchestrator pass before the Chairperson agent."""
        t0 = time.monotonic()
        orch_model = self._settings.orchestrator_model or model
        orch_caps = await self._model_manager.get_capabilities(orch_model)
        orch_messages = build_orchestrator_messages(
            user_question=user_question,
            all_tools=all_tools,
            memory_context="" if active.incognito else memory_context,
            recent_turn_hint=recent_turn_hint,
            timezone_name=self._settings.timezone,
            incognito=active.incognito,
        )
        orch_payload = build_orchestrator_payload(
            model=orch_model,
            messages=orch_messages,
            caps=orch_caps,
            default_num_ctx=effective_num_ctx,
            default_keep_alive=self._settings.default_keep_alive,
            think_override=think_override,
        )

        orch_task = task_queue.enqueue(
            kind="orchestrate",
            title=f"Plan & orchestrate ({len(all_tools)} tools)",
        )
        await task_queue.start(orch_task, detail="Thinking briefly & choosing tools")

        slot_acquired = await self._acquire_llm_slot(active)
        if not slot_acquired or active.cancel_event.is_set():
            raise asyncio.CancelledError()

        chunks_buf: list[str] = []
        think_buf: list[str] = []
        tag_splitter = _ThinkTagSplitter()

        def _on_response_open(resp: httpx.Response) -> None:
            active.upstream_response = resp

        stream_gen = self._ollama.chat_stream(
            orch_payload,
            on_response_open=_on_response_open,
        )
        timeout = self._settings.orchestrator_timeout_seconds
        try:
            async with asyncio.timeout(timeout):
                async for raw_chunk in stream_gen:
                    if active.cancel_event.is_set():
                        await active.close_upstream()
                        raise asyncio.CancelledError()
                    parsed = parse_chat_chunk(raw_chunk)
                    if parsed.error:
                        raise OllamaError(parsed.error, status_code=400, code="ollama_error")
                    if parsed.thinking_delta:
                        think_buf.append(parsed.thinking_delta)
                    if parsed.text_delta:
                        vis, in_thk = tag_splitter.feed(parsed.text_delta)
                        if in_thk:
                            think_buf.append(in_thk)
                        if vis:
                            chunks_buf.append(vis)
            tail_vis, tail_thk = tag_splitter.flush()
            if tail_thk:
                think_buf.append(tail_thk)
            if tail_vis:
                chunks_buf.append(tail_vis)
        except TimeoutError:
            dur_ms = int((time.monotonic() - t0) * 1000)
            await task_queue.finish(
                orch_task, status="timed_out", detail=f"Fallback after {dur_ms}ms"
            )
            return None, dur_ms, ""
        except (OllamaError, httpx.HTTPError) as exc:
            dur_ms = int((time.monotonic() - t0) * 1000)
            await task_queue.finish(orch_task, status="failed", detail=type(exc).__name__)
            return None, dur_ms, ""
        finally:
            await active.close_upstream()
            await stream_gen.aclose()
            self._release_llm_slot(active)

        dur_ms = int((time.monotonic() - t0) * 1000)
        raw_out = "".join(chunks_buf).strip()
        raw_think = " ".join("".join(think_buf).split()).strip()
        # Keep the abstracted thinking brief short & high-signal for the final Chairperson agent
        planner_brief = raw_think[:260].rstrip() if raw_think else ""
        allowed_map = {t.name: t for t in all_tools}
        plan = parse_orchestrator_plan(raw_out, allowed_tools=allowed_map, max_calls=3)
        if plan is None:
            await task_queue.finish(
                orch_task, status="done", detail=f"Fallback to standard loop ({dur_ms}ms)"
            )
            return None, dur_ms, planner_brief

        if not planner_brief and plan.reason:
            planner_brief = plan.reason[:200]

        summary = (
            f"Direct answer ({dur_ms}ms)"
            if plan.action == "direct"
            else (f"Dispatch {', '.join(c.tool_name for c in plan.calls)} ({dur_ms}ms)")
        )
        await task_queue.finish(orch_task, status="done", detail=summary)
        return plan, dur_ms, planner_brief

    async def _run_contained_model_pass(
        self,
        *,
        active: ActiveRun,
        payload: dict[str, Any],
        emit: Callable[[RunEvent], Any],
        task_queue: RunTaskQueue,
        task_title: str,
        task_detail: str,
        stage_key: str,
        stage_title: str,
        stream_to_stage: bool,
        timeout_seconds: float,
    ) -> tuple[str, str, int]:
        """Execute one abstracted council pass; output stays strictly inside its stage drawer."""
        t0 = time.monotonic()
        pass_task = task_queue.enqueue(kind="research_step", title=task_title)
        await task_queue.start(pass_task, detail=task_detail)

        slot_acquired = await self._acquire_llm_slot(active)
        if not slot_acquired or active.cancel_event.is_set():
            raise asyncio.CancelledError()

        chunks_buf: list[str] = []
        think_buf: list[str] = []
        tag_splitter = _ThinkTagSplitter()

        def _on_response_open(resp: httpx.Response) -> None:
            active.upstream_response = resp

        stream_gen = self._ollama.chat_stream(payload, on_response_open=_on_response_open)
        try:
            async with asyncio.timeout(timeout_seconds):
                async for raw_chunk in stream_gen:
                    if active.cancel_event.is_set():
                        await active.close_upstream()
                        raise asyncio.CancelledError()
                    parsed = parse_chat_chunk(raw_chunk)
                    if parsed.error:
                        raise OllamaError(parsed.error, status_code=400, code="ollama_error")
                    if parsed.thinking_delta:
                        think_buf.append(parsed.thinking_delta)
                    if parsed.text_delta:
                        vis, in_thk = tag_splitter.feed(parsed.text_delta)
                        if in_thk:
                            think_buf.append(in_thk)
                        if vis:
                            chunks_buf.append(vis)
                            if stream_to_stage:
                                await emit(
                                    RunEvent.agent_stage(
                                        stage=stage_key,
                                        title=stage_title,
                                        text=vis,
                                        done=False,
                                    )
                                )
            tail_vis, tail_thk = tag_splitter.flush()
            if tail_thk:
                think_buf.append(tail_thk)
            if tail_vis:
                chunks_buf.append(tail_vis)
                if stream_to_stage:
                    await emit(
                        RunEvent.agent_stage(
                            stage=stage_key,
                            title=stage_title,
                            text=tail_vis,
                            done=False,
                        )
                    )
        except TimeoutError:
            dur_ms = int((time.monotonic() - t0) * 1000)
            await task_queue.finish(
                pass_task, status="timed_out", detail=f"Skipped after {dur_ms}ms"
            )
            return "".join(chunks_buf).strip(), "".join(think_buf).strip(), dur_ms
        except (OllamaError, httpx.HTTPError) as exc:
            dur_ms = int((time.monotonic() - t0) * 1000)
            await task_queue.finish(pass_task, status="failed", detail=type(exc).__name__)
            return "".join(chunks_buf).strip(), "".join(think_buf).strip(), dur_ms
        finally:
            await active.close_upstream()
            await stream_gen.aclose()
            self._release_llm_slot(active)

        dur_ms = int((time.monotonic() - t0) * 1000)
        await task_queue.finish(pass_task, status="done", detail=f"Complete ({dur_ms}ms)")
        return "".join(chunks_buf).strip(), "".join(think_buf).strip(), dur_ms

    async def _run_query_rewriter_pass(
        self,
        *,
        active: ActiveRun,
        model: str,
        effective_num_ctx: int,
        think_override: bool | None,
        user_question: str,
        recent_context: str,
        emit: Callable[[RunEvent], Any],
        task_queue: RunTaskQueue,
        max_queries: int = 3,
    ) -> list[str]:
        """Run strict temperature=0.0 query rewriter producing 1-3 standalone keyword queries."""
        dt = get_datetime_context(self._settings.timezone)
        if not self._settings.enable_query_rewriter:
            return rewrite_queries_deterministic(user_question, dt=dt, max_queries=max_queries)

        rw_model = self._settings.orchestrator_model or model
        rw_caps = await self._model_manager.get_capabilities(rw_model)
        rw_messages = build_query_rewriter_messages(
            user_question=user_question,
            recent_context=recent_context,
            timezone_name=self._settings.timezone,
        )
        rw_payload = build_query_rewriter_payload(
            model=rw_model,
            messages=rw_messages,
            caps=rw_caps,
            default_num_ctx=effective_num_ctx,
            default_keep_alive=self._settings.default_keep_alive,
            think_override=think_override,
        )
        raw_out, _rw_think, _dur = await self._run_contained_model_pass(
            active=active,
            payload=rw_payload,
            emit=emit,
            task_queue=task_queue,
            task_title="Rewrite search queries",
            task_detail="Converting request into standalone keyword queries (temp=0.0)",
            stage_key="query_rewrite",
            stage_title="Query Rewriter",
            stream_to_stage=False,
            timeout_seconds=min(self._settings.orchestrator_timeout_seconds, 25.0),
        )
        return parse_rewritten_queries(
            raw_out,
            fallback_question=user_question,
            dt=dt,
            max_queries=max_queries,
        )

    async def _execute_run(
        self,
        *,
        active: ActiveRun,
        user_message: Message,
        preset: Preset,
        model_override: str | None,
        system_prompt_override: str | None,
        options_override: RunOptions | None,
        think_override: bool | None,
    ) -> None:
        run_id = active.run_id
        conversation_id = active.conversation_id
        model = model_override or preset.config.model or self._settings.default_model
        merged_options = self._merge_options(preset, options_override)
        effective_think = think_override if think_override is not None else merged_options.think
        include_thinking = (
            merged_options.include_thinking_in_history
            if merged_options.include_thinking_in_history is not None
            else self._settings.default_include_thinking_in_history
        )
        base_system_prompt = (
            system_prompt_override
            if system_prompt_override is not None
            else (preset.config.system_prompt or self._settings.default_system_prompt)
        )

        source_registry = SourceRegistry()
        collected_citations: list[CitationPart] = []
        collected_media: list[MediaPart] = []
        collected_files: list[FilePart] = []
        collected_tool_stages: OrderedDict[str, tuple[str, list[str], bool]] = OrderedDict()

        async def emit(event: RunEvent) -> None:
            if event.event == "citation":
                raw_source = str(event.data.get("source") or "")
                raw_title = str(event.data.get("title") or "")
                raw_snippet = str(event.data.get("snippet") or "")
                if raw_source:
                    rec = source_registry.register(
                        raw_source,
                        title=raw_title,
                        snippet=raw_snippet,
                    )
                    event.data["id"] = rec.id
                    event.data["source"] = rec.url
                    event.data["title"] = rec.title
                    collected_citations.append(
                        CitationPart(
                            id=rec.id,
                            title=rec.title,
                            source=rec.url,
                            snippet=raw_snippet,
                        )
                    )
                else:
                    collected_citations.append(
                        CitationPart(
                            id=str(event.data["id"]) if event.data.get("id") else None,
                            title=raw_title,
                            source=raw_source,
                            snippet=raw_snippet,
                        )
                    )
            elif event.event == "media":
                try:
                    collected_media.append(
                        MediaPart.model_validate({"type": "media", **event.data})
                    )
                except Exception:
                    logger.debug("Ignored invalid media event payload in run_id=%s", run_id)
            elif event.event == "file":
                try:
                    collected_files.append(FilePart.model_validate({"type": "file", **event.data}))
                except Exception:
                    logger.debug("Ignored invalid file event payload in run_id=%s", run_id)
            elif event.event == "agent.stage":
                sk = str(event.data.get("stage") or "")
                if sk.startswith("council_"):
                    st_title = str(event.data.get("title") or sk)
                    st_text = str(event.data.get("text") or "")
                    st_done = bool(event.data.get("done"))
                    prev_entry = collected_tool_stages.get(sk)
                    if prev_entry is None:
                        buf = [st_text] if st_text else []
                        collected_tool_stages[sk] = (st_title, buf, st_done)
                    else:
                        prev_title, prev_buf, prev_done = prev_entry
                        if st_text:
                            prev_buf.append(st_text)
                        collected_tool_stages[sk] = (
                            st_title or prev_title,
                            prev_buf,
                            st_done or prev_done,
                        )
            active.publish(event)

        task_queue = RunTaskQueue(run_id=run_id, emit=emit)
        active.task_queue = task_queue

        steps_completed = 0
        text_chunks: list[str] = []
        thinking_chunks: list[str] = []
        last_parent_id: str | None = user_message.id

        try:
            await self._repo.create_run(run_id=run_id, conversation_id=conversation_id)
            queued = self._llm_slots_busy()
            logger.info(
                "Starting run_id=%s conversation_id=%s model=%s preset=%s queued=%s",
                run_id,
                conversation_id,
                model,
                preset.name,
                queued,
            )
            await emit(
                RunEvent.run_start(
                    run_id=run_id,
                    conversation_id=conversation_id,
                    model=model,
                    preset=preset.name,
                    queued=queued,
                )
            )

            if active.cancel_event.is_set():
                raise asyncio.CancelledError()

            # Parallel pre-turn bootstrap: fetch model capabilities + thread history concurrently
            caps, full_history = await asyncio.gather(
                self._model_manager.get_capabilities(model),
                self._repo.load_thread(conversation_id, user_message.id),
            )
            runtime_profile = build_model_runtime_profile(model, caps, self._settings)
            await self._prepare_memory_for_llm(
                model=model,
                profile=runtime_profile,
                emit=emit,
            )

            # Apply model-size-aware defaults ONLY when user didn't explicitly override them
            explicit_num_ctx = (
                options_override.num_ctx
                if (options_override is not None and options_override.num_ctx is not None)
                else None
            )
            opt_updates: dict[str, Any] = {}
            if explicit_num_ctx is None and (
                merged_options.num_ctx is None
                or merged_options.num_ctx == self._settings.default_num_ctx
            ):
                opt_updates["num_ctx"] = runtime_profile.recommended_num_ctx
            if (
                merged_options.num_predict is None
                and runtime_profile.default_num_predict is not None
            ):
                opt_updates["num_predict"] = runtime_profile.default_num_predict
            if merged_options.num_thread is None and self._settings.default_num_thread is not None:
                opt_updates["num_thread"] = self._settings.default_num_thread
            if opt_updates:
                merged_options = merged_options.model_copy(update=opt_updates)

            user_plain_text = user_message.plain_text()
            user_file_parts = [p for p in user_message.parts if isinstance(p, FilePart)]
            attached_files_context = ""
            attached_images_b64: list[str] = []
            if user_file_parts and self._file_store is not None:
                att_blocks: list[str] = []
                per_file_cap = runtime_profile.per_file_max_chars
                total_att_cap = runtime_profile.total_files_max_chars
                used_att = 0
                loaded_names: list[str] = []
                for fp in user_file_parts[:6]:
                    fid = fp.file_id or (
                        fp.ref.split("/api/files/")[1].split("/")[0]
                        if "/api/files/" in fp.ref
                        else ""
                    )
                    rec = await self._file_store.get(fid) if fid else None
                    if rec is None:
                        continue
                    loaded_names.append(rec.filename)
                    if rec.file_format == "image" and "vision" in caps.capabilities:
                        b64 = self._file_store.read_image_base64(rec)
                        if b64:
                            attached_images_b64.append(b64)
                    snippet = (rec.extracted_text or "").strip()[:per_file_cap]
                    block = (
                        f"### Attached File: {rec.filename} "
                        f"({rec.file_format.upper()}, {format_size_bytes(rec.size_bytes)}"
                        + (f", {rec.summary}" if rec.summary else "")
                        + f")\n{snippet}"
                    )
                    if used_att + len(block) > total_att_cap and att_blocks:
                        break
                    att_blocks.append(block)
                    used_att += len(block)
                if att_blocks:
                    attached_files_context = (
                        "The user attached the following local file(s). Answer directly using "
                        "their extracted contents below:\n\n" + "\n\n".join(att_blocks)
                    )
                    base_system_prompt = (
                        f"{base_system_prompt}\n\n{attached_files_context}"
                        if base_system_prompt
                        else attached_files_context
                    )
                    if not user_plain_text.strip():
                        user_plain_text = (
                            f"Analyze and summarize the attached file(s): "
                            f"{', '.join(loaded_names)}."
                        )
                    await emit(
                        RunEvent.tool_status(
                            id="files:attached",
                            description=f"Loaded {len(loaded_names)} attached file(s)",
                            done=True,
                        )
                    )
            effective_num_ctx = merged_options.num_ctx or runtime_profile.recommended_num_ctx
            active.model = model
            active.num_ctx = effective_num_ctx
            active.think_override = think_override
            # In Auto mode, enable the model's native hidden thinking channel when supported
            # so thinking-trained models (e.g. Qwen3/Qwen3.5-Opus) NEVER leak raw
            # "Let me analyze..." monologue into the visible user reply!
            if effective_think is None and caps.supports_thinking:
                effective_think = True

            is_large_cpu_model = runtime_profile.is_large_cpu

            # Rolling conversation history compaction sized to the active model tier
            prepared_history = await prepare_conversation_history(
                conversation_id=conversation_id,
                history=full_history,
                memory_store=(
                    self._memory_store
                    if (self._settings.memory_enabled and not active.incognito)
                    else None
                ),
                window_messages=runtime_profile.history_window_messages,
                max_chars=runtime_profile.history_max_chars,
                summary_max_chars=runtime_profile.history_summary_max_chars,
                strip_prior_tools=True,
                max_prior_assistant_chars=runtime_profile.max_prior_assistant_chars,
            )
            history = list(prepared_history.recent_messages)
            rolling_history_summary = "" if active.incognito else prepared_history.rolling_summary

            # Collection-wide MEMORILLA Learned Memory Slot readout (skipped in Incognito
            # and skipped on standalone creative/writing/getting-started prompts so unrelated
            # cross-session facts NEVER hijack small or non-thinking models!).
            memory_context = ""
            memorilla_readout: MemorillaReadout | None = None
            recalled_archive_hits: list[Any] = []
            has_strong_archive_context = False
            is_small_model = (
                runtime_profile.parameter_size_b is not None
                and runtime_profile.parameter_size_b < 2.5
            )
            is_overview = is_memory_overview_query(user_plain_text)
            wants_personal_or_memory = bool(_PERSONAL_OR_MEMORY_REF_RE.search(user_plain_text))
            is_standalone_task = (
                bool(_STANDALONE_CREATIVE_OR_GUIDE_RE.search(user_plain_text))
                and not wants_personal_or_memory
                and not is_overview
                and "http://" not in user_plain_text.lower()
                and "https://" not in user_plain_text.lower()
            )
            slot_token_budget = runtime_profile.memory_token_budget
            if (
                not active.incognito
                and not is_standalone_task
                and self._memory_store is not None
                and self._settings.memory_enabled
            ):
                mem_budget = (
                    min(runtime_profile.memory_recall_max_chars + 240, 800)
                    if (is_overview and is_large_cpu_model)
                    else (1100 if is_overview else runtime_profile.memory_recall_max_chars)
                )
                try:
                    mem_sections: list[str] = []
                    if is_overview:
                        overview = await self._memory_store.build_memory_overview(
                            exclude_conversation_id=conversation_id,
                            max_chars=mem_budget,
                        )
                        if overview:
                            mem_sections.append(overview)
                            logger.info(
                                "Built memory/history overview run_id=%s chars=%d",
                                run_id,
                                len(overview),
                            )
                    else:
                        memorilla_readout = await self._memory_store.read_memory_slots(
                            user_plain_text,
                            exclude_conversation_id=conversation_id,
                            max_tokens=slot_token_budget,
                            slot_count=self._settings.memory_slot_count,
                        )
                        recalled_archive_hits = [
                            s
                            for s in memorilla_readout.archive_slots
                            if len(s.content.strip()) >= 80
                        ]
                        total_archive_chars = sum(
                            len(s.content.strip()) for s in recalled_archive_hits
                        )
                        has_strong_archive_context = total_archive_chars >= 140 and any(
                            s.score >= 0.36 for s in recalled_archive_hits
                        )
                        if memorilla_readout.formatted_block:
                            mem_sections.append(memorilla_readout.formatted_block)
                            logger.info(
                                "Recalled MEMORILLA slots run_id=%s slots=%d/%d "
                                "scanned_docs=%d scanned_chunks=%d est_tokens=%d/%d "
                                "strong_archive=%s",
                                run_id,
                                len(memorilla_readout.slots),
                                memorilla_readout.slot_count_total,
                                memorilla_readout.collection_docs_scanned,
                                memorilla_readout.collection_chunks_scanned,
                                memorilla_readout.estimated_tokens,
                                memorilla_readout.max_tokens,
                                has_strong_archive_context,
                            )
                        has_fact_hit = any(s.kind == "fact" for s in memorilla_readout.slots)
                        # Only append generic durable user facts when the user actually
                        # referenced themselves/their setup/memory (never pollute unrelated tasks!)
                        if not has_fact_hit and wants_personal_or_memory:
                            facts_brief = await self._memory_store.format_durable_facts_brief(
                                limit=3, max_chars=220
                            )
                            if facts_brief:
                                mem_sections.append(facts_brief)
                    memory_context = "\n\n".join(mem_sections)
                except Exception as exc:
                    logger.warning(
                        "Latent memory recall skipped for run_id=%s (%s)",
                        run_id,
                        type(exc).__name__,
                    )

            all_enabled_tools = (
                self._registry.enabled_for(preset.config) if caps.supports_tools else []
            )
            if active.incognito:
                all_enabled_tools = [t for t in all_enabled_tools if t.name != "memory_search"]

            # Detect whether this conversation is actively researching a live topic so
            # follow-up questions (e.g. "what are the hardcore fans saying") ALWAYS stay grounded!
            prior_thread = [m for m in full_history if m.id != user_message.id]
            has_recent_web_research = any(
                isinstance(p, CitationPart)
                or (isinstance(p, ToolCallPart) and p.name in ("web_search", "fetch_url"))
                for m in prior_thread[-6:]
                for p in m.parts
            )
            # Resolve generic `/<skill-name>` or custom skill slash command before routing
            # (keeps built-in /search, /research, /council, /media, /archive, /memory, /todo).
            _core_slash_cmds = {
                "/search",
                "/research",
                "/council",
                "/media",
                "/archive",
                "/memory",
                "/todo",
                "/todos",
            }
            explicit_slash_skill = None
            routing_input_text = user_plain_text
            if self._skill_registry is not None and user_plain_text.strip().startswith("/"):
                slash_parts = user_plain_text.strip().split(None, 1)
                first_tok = slash_parts[0].lower()
                if first_tok not in _core_slash_cmds:
                    slash_spec = self._skill_registry.get_by_slash(
                        first_tok, include_disabled=False
                    )
                    if slash_spec is not None:
                        explicit_slash_skill = slash_spec
                        routing_input_text = (
                            slash_parts[1].strip()
                            if len(slash_parts) > 1 and slash_parts[1].strip()
                            else f"Help me using the {slash_spec.name} skill."
                        )

            route = route_user_turn(
                routing_input_text,
                all_enabled_tools,
                enable_proactive_grounding=self._settings.proactive_grounding,
                has_strong_archive_context=has_strong_archive_context,
                has_recent_web_research=has_recent_web_research,
            )
            logger.info(
                "Routed run_id=%s mode=%s reason=%s tools=%d orchestrate=%s",
                run_id,
                route.mode,
                route.reason,
                len(route.selected_tools),
                route.orchestrate,
            )

            # Abstracted Short-Thinking Orchestrator Pass:
            # Sees MEMORILLA collection-wide memory slots + compact catalog of ALL enabled
            # tools (web_search, fetch_url, memory_search, media, consult_council, etc.),
            # thinks briefly inside its hidden thinking channel, and passes a short Planner
            # Brief + executed tool results to the final Chairperson agent!
            planned_calls: list[ProactiveCall] = list(route.proactive_calls)
            active_skill_name = (
                explicit_slash_skill.name
                if explicit_slash_skill is not None
                else route.active_skill_name
            )
            if (
                active_skill_name is None
                and self._skill_registry is not None
                and route.reason
                not in ("slash_search_command", "slash_research_command", "slash_council_command")
            ):
                matched_skills = self._skill_registry.match_skills_for_prompt(
                    route.effective_user_text or routing_input_text,
                    max_matches=1,
                )
                if matched_skills:
                    active_skill_name = matched_skills[0].name

            # When an enabled skill declares `allowed_tools` (e.g. `skill-creator` needs
            # `create_skill`, `docx`/`xlsx`/`pptx`/`pdf` need document generator tools),
            # ensure those enabled tools are attached to the model!
            is_skill_authoring_turn = active_skill_name == "skill-creator"
            is_doc_skill_turn = active_skill_name in ("docx", "xlsx", "pptx", "pdf")
            if active_skill_name and self._skill_registry is not None:
                matched_spec = self._skill_registry.get(active_skill_name, include_disabled=False)
                next_tools = list(route.selected_tools)
                next_mode = route.mode
                next_eff_text = route.effective_user_text
                if matched_spec is not None and matched_spec.allowed_tools and all_enabled_tools:
                    by_tool_name = {t.name: t for t in all_enabled_tools}
                    extra_skill_tools = [
                        by_tool_name[tn]
                        for tn in matched_spec.allowed_tools
                        if tn in by_tool_name
                        and all(existing.name != tn for existing in next_tools)
                    ]
                    if extra_skill_tools:
                        next_tools.extend(extra_skill_tools)
                    if (
                        (is_skill_authoring_turn or is_doc_skill_turn)
                        and next_mode == "direct"
                        and next_tools
                    ):
                        next_mode = "tool_loop"
                if explicit_slash_skill is not None and not next_eff_text:
                    next_eff_text = routing_input_text
                if (
                    next_tools != route.selected_tools
                    or next_mode != route.mode
                    or next_eff_text != route.effective_user_text
                ):
                    from dataclasses import replace as dc_replace

                    route = dc_replace(
                        route,
                        mode=next_mode,
                        selected_tools=next_tools,
                        effective_user_text=next_eff_text,
                    )

            use_proactive_exec = route.mode == "proactive_ground" and bool(planned_calls)
            orchestrator_chose_direct = False
            planner_brief = ""

            prior_msgs = [m for m in history if m.id != user_message.id][-2:]
            recent_turn_context = " | ".join(
                f"{m.role}: {strip_think_blocks(m.plain_text())[:140]}"
                for m in prior_msgs
                if strip_think_blocks(m.plain_text()).strip()
            )
            # Clean visible text of the immediately preceding assistant turn (no <think>/tools)
            prior_assistant_text = ""
            for m in reversed(prior_msgs):
                if m.role == "assistant":
                    vis_txt = strip_think_blocks(
                        "\n".join(
                            p.text.strip()
                            for p in m.parts
                            if isinstance(p, TextPart) and p.text.strip()
                        )
                    )
                    if vis_txt:
                        prior_assistant_text = vis_txt[:450]
                        break

            # Strict Query Rewriting for proactive `/search` commands: NEVER pass raw or
            # truncated user sentences to SearXNG!
            if (
                use_proactive_exec
                and route.reason == "slash_search_command"
                and any(c.tool_name == "web_search" for c in planned_calls)
            ):
                rewritten_qs = await self._run_query_rewriter_pass(
                    active=active,
                    model=model,
                    effective_num_ctx=effective_num_ctx,
                    think_override=think_override,
                    user_question=route.effective_user_text or user_plain_text,
                    recent_context=recent_turn_context,
                    emit=emit,
                    task_queue=task_queue,
                    max_queries=3,
                )
                if rewritten_qs:
                    planned_calls = [
                        ProactiveCall(
                            tool_name="web_search",
                            arguments={"query": rq, "deep": True},
                        )
                        for rq in rewritten_qs
                    ]

            if route.orchestrate and self._settings.enable_fast_orchestrator and all_enabled_tools:
                recent_hint = recent_turn_context
                existing_todos = await self._repo.list_todos(conversation_id)
                pending_todos = [t for t in existing_todos if not t.done]
                if pending_todos:
                    todo_hint = "; ".join(f"#{t.id} {t.text[:60]}" for t in pending_todos[:4])
                    recent_hint = (
                        f"{recent_hint} | Pending Todos: {todo_hint}"
                        if recent_hint
                        else f"Pending Todos: {todo_hint}"
                    )
                orch_plan, orch_ms, planner_brief = await self._run_orchestrator_pass(
                    active=active,
                    model=model,
                    effective_num_ctx=effective_num_ctx,
                    think_override=think_override,
                    user_question=route.effective_user_text or user_plain_text,
                    all_tools=all_enabled_tools,
                    memory_context=memory_context,
                    recent_turn_hint=recent_hint,
                    emit=emit,
                    task_queue=task_queue,
                )
                if orch_plan is not None:
                    logger.info(
                        "Orchestrator decided run_id=%s action=%s calls=%d duration_ms=%d",
                        run_id,
                        orch_plan.action,
                        len(orch_plan.calls),
                        orch_ms,
                    )
                    if orch_plan.action == "direct":
                        orchestrator_chose_direct = True
                    elif orch_plan.action == "tools" and orch_plan.calls:
                        eff_dt_orch = get_datetime_context(self._settings.timezone)
                        eff_orig_q = route.effective_user_text or user_plain_text
                        sanitized_orch_calls: list[ProactiveCall] = []
                        for c in orch_plan.calls:
                            c_args = dict(c.arguments)
                            if c.tool_name == "web_search" and c_args.get("query"):
                                raw_q = str(c_args["query"])
                                clean_q = inject_comparison_year(
                                    sanitize_search_query(raw_q, dt=eff_dt_orch, max_words=10)
                                    or raw_q,
                                    eff_dt_orch,
                                    original_prompt=eff_orig_q,
                                )
                                c_args["query"] = clean_q
                            sanitized_orch_calls.append(
                                ProactiveCall(tool_name=c.tool_name, arguments=c_args)
                            )
                        planned_calls = sanitized_orch_calls
                        use_proactive_exec = True
                        if any(c.tool_name.startswith("media_") for c in orch_plan.calls):
                            active_skill_name = active_skill_name or "media-curator"

            # Progressive Disclosure Skill Injection:
            # 1) When a specific enabled skill is activated (via `/<skill>` or intent match),
            #    inject its focused SKILL.md guidance (plus resource pointers) and emit a live
            #    UI status chip so the user sees the active skill immediately.
            # 2) Otherwise on tool turns, include only the compact 1-line enabled skills list
            #    (~40 tok) so the model can progressively call `load_skill(name)` on demand.
            if self._skill_registry is not None:
                if active_skill_name:
                    active_skill = self._skill_registry.get(
                        active_skill_name, include_disabled=False
                    )
                    if active_skill is not None and active_skill.body:
                        skill_cap = runtime_profile.skill_excerpt_max_chars
                        skill_excerpt = active_skill.body[:skill_cap].strip()
                        if active_skill.resources:
                            res_str = ", ".join(active_skill.resources[:4])
                            skill_excerpt += (
                                f"\n\nBundled resources (`read_skill_resource`): {res_str}"
                            )
                        base_system_prompt = (
                            f"{base_system_prompt}\n\n[Active Skill: {active_skill.name}]\n"
                            f"{skill_excerpt}"
                            if base_system_prompt
                            else f"[Active Skill: {active_skill.name}]\n{skill_excerpt}"
                        )
                        await emit(
                            RunEvent.tool_status(
                                id=f"skill:{active_skill.name}",
                                description=f"Active Skill · {active_skill.name}",
                                done=True,
                            )
                        )
                elif route.mode == "tool_loop" and any(
                    t.name == "load_skill" for t in route.selected_tools
                ):
                    compact_skills_line = self._skill_registry.format_compact_enabled_names()
                    if compact_skills_line:
                        base_system_prompt = (
                            f"{base_system_prompt}\n\n{compact_skills_line}"
                            if base_system_prompt
                            else compact_skills_line
                        )

            # Surface clickable archive source cards immediately when answering directly from
            # Memorilla archived context (so clicking [1] opens the Local Markdown Reader!)
            if (route.mode == "direct" or orchestrator_chose_direct) and recalled_archive_hits:
                seen_arch_urls: set[str] = set()
                for ahit in recalled_archive_hits:
                    norm_arch = normalize_source_url(ahit.source_ref)
                    if not norm_arch or norm_arch in seen_arch_urls:
                        continue
                    seen_arch_urls.add(norm_arch)
                    rec = source_registry.register(
                        ahit.source_ref,
                        title=ahit.title,
                        snippet=ahit.content[:240],
                        passage=ahit.content,
                    )
                    await emit(
                        RunEvent.citation(
                            id=rec.id,
                            title=rec.title,
                            source=rec.url,
                            snippet=ahit.content[:240],
                        )
                    )
                await emit(
                    RunEvent.tool_status(
                        id="memory:archive",
                        description=(
                            f"Loaded context from {len(seen_arch_urls)} archived page(s) "
                            "via Memorilla."
                        ),
                        done=True,
                    )
                )

            # ------------------------------------------------------------------
            # LOOP 1: Direct Chat / Proactive Grounding / Staged Tool Loop
            # ------------------------------------------------------------------
            used_tools = False
            final_text_emitted = False
            final_assistant_text = ""
            final_assistant_msg_id: str | None = None
            final_citations: list[CitationPart] = []
            research_notes: list[str] = [planner_brief] if planner_brief else []
            stage1_notes: list[str] = []
            tool_observations: list[tuple[str, dict[str, Any], bool, str]] = []
            seen_call_keys: set[str] = set()

            # Fast CPU path: for explicit slash commands, URLs, or fast no-think orchestrator
            # tool plans, run all chosen RAG/memory/media tools concurrently (~2-4s), then hand
            # unified grounded evidence + MEMORILLA memory slots directly to Loop 2!
            if use_proactive_exec and planned_calls:
                used_tools = True
                proactive_parsed = [
                    ParsedToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name=pc.tool_name,
                        arguments=pc.arguments,
                    )
                    for pc in planned_calls
                ]
                tc_parts: dict[str, ToolCallPart] = {}
                msg_parts: list[MessagePart] = []
                for call in proactive_parsed:
                    tc_part = ToolCallPart(
                        id=call.id,
                        name=call.name,
                        arguments=call.arguments,
                        status="running",
                    )
                    tc_parts[call.id] = tc_part
                    msg_parts.append(tc_part)
                    await emit(
                        RunEvent.tool_call(
                            id=call.id,
                            name=call.name,
                            arguments=call.arguments,
                        )
                    )

                proactive_msg = await self._repo.add_message(
                    conversation_id=conversation_id,
                    parent_id=last_parent_id,
                    role="assistant",
                    parts=msg_parts,
                    model=model,
                )
                last_parent_id = proactive_msg.id
                history.append(proactive_msg)
                await emit(RunEvent.message_done(message_id=proactive_msg.id))

                queued_proactive = [
                    (
                        call,
                        task_queue.enqueue(
                            kind="tool_execution",
                            title=f"Run {call.name}",
                        ),
                    )
                    for call in proactive_parsed
                ]

                # Long-running multi-query research todo tracking:
                # When 2+ targeted web_search queries are dispatched, track each angle as a
                # persistent conversation todo item (in_progress -> done) so the user & Pass 2
                # see exact coverage across all planned research subtopics!
                proactive_search_calls = [c for c in proactive_parsed if c.name == "web_search"]
                proactive_todo_by_call: dict[str, int] = {}
                if len(proactive_search_calls) >= 2:
                    added_p_todos = await self._repo.add_todos(
                        conversation_id,
                        [
                            f"Search: {str(c.arguments.get('query') or '')[:90]}"
                            for c in proactive_search_calls
                        ],
                        status="in_progress",
                        notes="Agent 1 targeted search",
                        source="agent",
                    )
                    for sc, td in zip(proactive_search_calls, added_p_todos, strict=False):
                        proactive_todo_by_call[sc.id] = td.id
                    await emit(
                        RunEvent.todo_updated(
                            conversation_id=conversation_id,
                            items=await self._repo.list_todos(conversation_id),
                        )
                    )

                async def _exec_proactive_item(
                    call: ParsedToolCall, tool_task: AgentTask
                ) -> tuple[ParsedToolCall, AgentTask, ToolResult, str, str, int]:
                    await task_queue.start(tool_task)
                    t0 = time.monotonic()
                    res, src, appr = await self._run_tool_call(
                        active=active,
                        call=call,
                        history=history,
                        emit=emit,
                        source_registry=source_registry,
                    )
                    dur_ms = int((time.monotonic() - t0) * 1000)
                    await task_queue.finish(
                        tool_task,
                        status="done" if res.ok else "failed",
                        detail=f"{dur_ms}ms ({len(res.content)} chars)",
                    )
                    todo_num = proactive_todo_by_call.get(call.id)
                    if todo_num is not None:
                        await self._repo.update_todos(
                            conversation_id,
                            [todo_num],
                            status="done" if res.ok else "pending",
                            notes=(
                                f"Gathered {len(res.content)} chars ({dur_ms}ms)"
                                if res.ok
                                else "Search failed"
                            ),
                        )
                        await emit(
                            RunEvent.todo_updated(
                                conversation_id=conversation_id,
                                items=await self._repo.list_todos(conversation_id),
                            )
                        )
                    return call, tool_task, res, src, appr, dur_ms

                # Run read-only non-approval tools concurrently; approval tools sequentially
                enabled_by_name = {t.name: t for t in all_enabled_tools}
                parallel_items: list[tuple[ParsedToolCall, AgentTask]] = []
                serial_items: list[tuple[ParsedToolCall, AgentTask]] = []
                for c, t in queued_proactive:
                    tool_obj = enabled_by_name.get(c.name)
                    if tool_obj is not None and tool_obj.requires_approval:
                        serial_items.append((c, t))
                    else:
                        parallel_items.append((c, t))

                proactive_results: list[
                    tuple[ParsedToolCall, AgentTask, ToolResult, str, str, int]
                ] = []
                if len(parallel_items) > 1:
                    proactive_results.extend(
                        await asyncio.gather(
                            *(_exec_proactive_item(c, t) for c, t in parallel_items)
                        )
                    )
                else:
                    for c, t in parallel_items:
                        proactive_results.append(await _exec_proactive_item(c, t))
                for c, t in serial_items:
                    proactive_results.append(await _exec_proactive_item(c, t))

                any_proactive_ok = False
                for (
                    call,
                    _tool_task,
                    result,
                    source_name,
                    approved_by,
                    duration_ms,
                ) in proactive_results:
                    if result.ok:
                        any_proactive_ok = True
                    tool_observations.append((call.name, call.arguments, result.ok, result.content))
                    tc_parts[call.id].status = "done" if result.ok else "error"
                    if not active.incognito:
                        await self._repo.record_tool_call(
                            call_id=call.id,
                            run_id=run_id,
                            message_id=proactive_msg.id,
                            name=call.name,
                            source=source_name,
                            arguments=call.arguments,
                            result=result.content,
                            ok=result.ok,
                            approved_by=approved_by,
                            duration_ms=duration_ms,
                        )
                    tool_msg = await self._repo.add_message(
                        conversation_id=conversation_id,
                        parent_id=last_parent_id,
                        role="tool",
                        parts=[
                            ToolResultPart(
                                call_id=call.id,
                                ok=result.ok,
                                content=result.content,
                            )
                        ],
                        model=model,
                    )
                    last_parent_id = tool_msg.id
                    history.append(tool_msg)
                    await emit(
                        RunEvent.tool_result(
                            id=call.id,
                            ok=result.ok,
                            content=result.content,
                        )
                    )

                await self._repo.update_message_parts(proactive_msg.id, proactive_msg.parts)

                # Auto-fallback: if explicit URL fetch(es) failed (e.g. HTTP 403) and the user
                # asked a broader question, immediately run web_search before handing off!
                if not any_proactive_ok and route.fallback_search_query:
                    eff_dt_fb = get_datetime_context(self._settings.timezone)
                    clean_fb_q = inject_comparison_year(
                        sanitize_search_query(
                            route.fallback_search_query, dt=eff_dt_fb, max_words=10
                        )
                        or route.fallback_search_query,
                        eff_dt_fb,
                        original_prompt=user_plain_text,
                    )
                    fb_call = ParsedToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name="web_search",
                        arguments={"query": clean_fb_q, "deep": True},
                    )
                    fb_tc_part = ToolCallPart(
                        id=fb_call.id,
                        name=fb_call.name,
                        arguments=fb_call.arguments,
                        status="running",
                    )
                    await emit(
                        RunEvent.tool_call(
                            id=fb_call.id,
                            name=fb_call.name,
                            arguments=fb_call.arguments,
                        )
                    )
                    fb_msg = await self._repo.add_message(
                        conversation_id=conversation_id,
                        parent_id=last_parent_id,
                        role="assistant",
                        parts=[fb_tc_part],
                        model=model,
                    )
                    last_parent_id = fb_msg.id
                    history.append(fb_msg)
                    await emit(RunEvent.message_done(message_id=fb_msg.id))

                    fb_task = task_queue.enqueue(
                        kind="tool_execution",
                        title="Fallback web_search",
                    )
                    _, _, fb_res, fb_src, fb_appr, fb_dur = await _exec_proactive_item(
                        fb_call, fb_task
                    )
                    tool_observations.append(
                        (fb_call.name, fb_call.arguments, fb_res.ok, fb_res.content)
                    )
                    fb_tc_part.status = "done" if fb_res.ok else "error"
                    if not active.incognito:
                        await self._repo.record_tool_call(
                            call_id=fb_call.id,
                            run_id=run_id,
                            message_id=fb_msg.id,
                            name=fb_call.name,
                            source=fb_src,
                            arguments=fb_call.arguments,
                            result=fb_res.content,
                            ok=fb_res.ok,
                            approved_by=fb_appr,
                            duration_ms=fb_dur,
                        )
                    fb_tool_msg = await self._repo.add_message(
                        conversation_id=conversation_id,
                        parent_id=last_parent_id,
                        role="tool",
                        parts=[
                            ToolResultPart(
                                call_id=fb_call.id,
                                ok=fb_res.ok,
                                content=fb_res.content,
                            )
                        ],
                        model=model,
                    )
                    last_parent_id = fb_tool_msg.id
                    history.append(fb_tool_msg)
                    await emit(
                        RunEvent.tool_result(
                            id=fb_call.id,
                            ok=fb_res.ok,
                            content=fb_res.content,
                        )
                    )
                    await self._repo.update_message_parts(fb_msg.id, fb_msg.parts)

                # Skip Loop 1 LLM tool-planning and go straight to Loop 2 grounded drafting!
                enabled_tools: list[Any] = []
                tool_schemas = None
                loop1_steps = 0
            elif orchestrator_chose_direct:
                enabled_tools = []
                tool_schemas = None
                loop1_steps = 1
            else:
                enabled_tools = route.selected_tools if route.mode == "tool_loop" else []
                tool_schemas = (
                    self._registry.schemas(enabled_tools, compact=True) if enabled_tools else None
                )
                loop1_steps = preset.config.max_steps if enabled_tools else 1

            effective_user_question = route.effective_user_text or user_plain_text

            async def _ensure_media_cards_for_answer(answer_text: str) -> None:
                """Guarantee media card list output & hydrate descriptions for any media turn."""
                if active_skill_name != "media-curator" or not answer_text.strip():
                    return
                entries = extract_recommended_entries_from_prose(answer_text, max_titles=8)
                if not entries:
                    return

                # 1. If Stage 1 already emitted cards, hydrate their descriptions from model prose
                if collected_media:
                    desc_map = {re.sub(r"[^a-z0-9]+", "", t.lower()): d for t, _, d in entries if d}
                    if desc_map:
                        for shelf in collected_media:
                            for idx_i, item in enumerate(shelf.items):
                                if item.description:
                                    continue
                                key = re.sub(r"[^a-z0-9]+", "", item.title.lower())
                                if key in desc_map:
                                    shelf.items[idx_i] = item.model_copy(
                                        update={"description": desc_map[key]}
                                    )
                    return

                # 2. No media cards emitted yet (e.g. model used web_search RAG or prose picks):
                #    materialize cards for EVERY model-recommended title via local Media Curator!
                media_tool = next(
                    (
                        t
                        for t in all_enabled_tools
                        if t.name == "media_curate" and not t.requires_approval
                    ),
                    None,
                )
                if media_tool is None:
                    return
                title_args = [f"{t} ({y})" if y else t for t, y, _ in entries]
                desc_args = {t: d for t, _, d in entries if d}
                try:
                    enrich_call = ParsedToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name="media_curate",
                        arguments={
                            "query": effective_user_question,
                            "media_type": "auto",
                            "titles": title_args,
                            "descriptions": desc_args,
                        },
                    )
                    await self._run_tool_call(
                        active=active,
                        call=enrich_call,
                        history=history,
                        emit=emit,
                        source_registry=source_registry,
                    )
                except Exception:
                    pass

            # Keep `role="system"` 100% static across turns so Ollama's KV prefix cache hits!
            # Dynamic per-turn MEMORILLA slots & rolling summary attach right before the newest
            # user message instead of busting the system prompt KV cache every turn.
            # On small non-thinking models (e.g. llama3.2:1b) during direct chat, keep context
            # razor-clean: only inject cross-session memory if explicitly requested or backed
            # by a strong archive match.
            effective_loop1_memory = memory_context or None
            if (
                not enabled_tools
                and is_small_model
                and not caps.supports_thinking
                and not wants_personal_or_memory
                and not is_overview
                and not has_strong_archive_context
            ):
                effective_loop1_memory = None

            # KV-cache-friendly memory placement:
            # - On Turn 1 (no prior conversation KV prefix yet), place relevant memory cleanly in
            #   `role="system"` so small models keep background facts separate from the user prompt.
            # - On Turn 2+, keep `role="system"` 100% static so Ollama's KV prefix cache hits across
            #   all prior turns, attaching dynamic per-turn memory right before the newest user msg!
            is_first_turn = len(history) <= 1
            system_prompt = build_system_prompt(
                base_system_prompt,
                enabled_tools=enabled_tools,
                timezone_name=self._settings.timezone,
                history_summary=rolling_history_summary if is_first_turn else None,
                memory_context=effective_loop1_memory if is_first_turn else None,
                incognito=active.incognito,
                supports_thinking=caps.supports_thinking,
                is_small_model=is_small_model,
            )
            turn_memory_block = (
                ""
                if is_first_turn
                else format_turn_memory_context(
                    history_summary=rolling_history_summary or None,
                    memory_context=effective_loop1_memory,
                    incognito=active.incognito,
                )
            )

            stub_nudge_used = False
            for step_idx in range(loop1_steps):
                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                steps_completed += 1
                text_chunks = []
                thinking_chunks = []

                step_task = task_queue.enqueue(
                    kind="research_step",
                    title=(
                        f"Research step {step_idx + 1}"
                        if (enabled_tools and step_idx > 0)
                        else ("Planning & answering" if enabled_tools else "Generating response")
                    ),
                )
                await task_queue.start(step_task, detail="Sending context to model")

                latest_tool_budget = runtime_profile.latest_tool_max_chars
                compact_history = self._compact_history_for_loop(
                    history,
                    latest_tool_max_chars=latest_tool_budget,
                )
                # Do not pass previous assistant <think> blocks into Stage 1 research turns
                ollama_messages = messages_to_ollama(
                    compact_history,
                    system_prompt=system_prompt,
                    include_thinking=False if enabled_tools else include_thinking,
                )
                if turn_memory_block:
                    for om in reversed(ollama_messages):
                        if om.get("role") == "user":
                            orig_user_content = str(om.get("content") or "")
                            om["content"] = f"{turn_memory_block}\n\n{orig_user_content}"
                            break
                if attached_images_b64:
                    for om in reversed(ollama_messages):
                        if om.get("role") == "user":
                            om["images"] = attached_images_b64
                            break
                payload = build_chat_payload(
                    model=model,
                    messages=ollama_messages,
                    tools=tool_schemas,
                    options=merged_options,
                    default_num_ctx=effective_num_ctx,
                    default_keep_alive=self._settings.default_keep_alive,
                    think=effective_think,
                    caps=caps,
                    stream=True,
                )

                buffer_step = bool(enabled_tools)
                step_base_messages = ollama_messages
                try:
                    step_res = await self._stream_llm_step(
                        active=active,
                        payload=payload,
                        emit=emit,
                        task_queue=task_queue,
                        current_task=step_task,
                        heartbeat_label="Model reading context on CPU",
                        first_token_timeout=runtime_profile.first_token_timeout_seconds,
                        chunk_timeout=runtime_profile.chunk_timeout_seconds,
                        text_sink=text_chunks,
                        thinking_sink=thinking_chunks,
                        buffer_pre_tool=buffer_step,
                        max_thinking_chars=(
                            0
                            if (enabled_tools or not caps.supports_thinking)
                            else self._settings.max_thinking_chars
                        ),
                    )
                except _StepStallTimeout as stall:
                    await task_queue.finish(step_task, status="timed_out", detail=str(stall))
                    logger.warning(
                        "Loop 1 step timed out run_id=%s step=%d phase=%s tier=%s",
                        run_id,
                        step_idx + 1,
                        stall.phase,
                        runtime_profile.tier,
                    )
                    if thinking_chunks:
                        research_notes.append("".join(thinking_chunks).strip())
                    if used_tools or tool_observations:
                        # We already have research data: hand straight off to Loop 2!
                        text_chunks = []
                        thinking_chunks = []
                        break
                    # Auto-compact retry on Step 1 prompt prefill stall: shed tools, memory,
                    # and older turns so big CPU models answer cleanly instead of 504ing!
                    can_retry_slim = (
                        step_idx == 0
                        and stall.phase == "prompt prefill"
                        and runtime_profile.first_token_timeout_seconds >= 30.0
                        and (
                            bool(tool_schemas)
                            or bool(turn_memory_block)
                            or len(compact_history) > 2
                            or effective_num_ctx > 2048
                        )
                    )
                    if not can_retry_slim:
                        raise OllamaError(
                            str(stall), status_code=504, code="llm_timeout"
                        ) from stall

                    slim_task = task_queue.enqueue(
                        kind="compact_retry",
                        title="Retry with lean CPU context",
                    )
                    await task_queue.start(
                        slim_task,
                        detail="Trimming context & tool schemas for fast CPU response",
                    )
                    slim_system = build_system_prompt(
                        base_system_prompt,
                        enabled_tools=(),
                        timezone_name=self._settings.timezone,
                        history_summary=None,
                        memory_context=None,
                        incognito=active.incognito,
                    )
                    slim_history = compact_history[-2:]
                    slim_messages = messages_to_ollama(
                        slim_history,
                        system_prompt=slim_system,
                        include_thinking=False,
                    )
                    slim_options = merged_options.model_copy(
                        update={"num_ctx": min(effective_num_ctx, 2048)}
                    )
                    slim_payload = build_chat_payload(
                        model=model,
                        messages=slim_messages,
                        tools=None,
                        options=slim_options,
                        default_num_ctx=min(effective_num_ctx, 2048),
                        default_keep_alive=self._settings.default_keep_alive,
                        think=effective_think,
                        caps=caps,
                        stream=True,
                    )
                    text_chunks = []
                    thinking_chunks = []
                    try:
                        step_base_messages = slim_messages
                        step_res = await self._stream_llm_step(
                            active=active,
                            payload=slim_payload,
                            emit=emit,
                            task_queue=task_queue,
                            current_task=slim_task,
                            heartbeat_label="Retrying with lean context on CPU",
                            first_token_timeout=runtime_profile.first_token_timeout_seconds,
                            chunk_timeout=runtime_profile.chunk_timeout_seconds,
                            text_sink=text_chunks,
                            thinking_sink=thinking_chunks,
                            buffer_pre_tool=False,
                            max_thinking_chars=self._settings.max_thinking_chars,
                        )
                        await task_queue.finish(slim_task, status="done", detail="Recovered")
                    except _StepStallTimeout as slim_stall:
                        await task_queue.finish(
                            slim_task, status="timed_out", detail=str(slim_stall)
                        )
                        raise OllamaError(
                            str(slim_stall), status_code=504, code="llm_timeout"
                        ) from slim_stall

                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                collected_calls = list(step_res.tool_calls)
                assistant_text = step_res.text

                # Fallback parser: if a local model emitted raw `<tool_call>{...}</tool_call>`
                # inside content that Ollama's template parser missed, recover it cleanly!
                if not collected_calls and enabled_tools and "<tool_call>" in assistant_text:
                    recovered_calls, cleaned_text = self._extract_inline_tool_calls(
                        assistant_text,
                        allowed_names={t.name for t in enabled_tools},
                    )
                    if recovered_calls:
                        collected_calls = recovered_calls
                        assistant_text = cleaned_text
                        for rcall in recovered_calls:
                            await emit(
                                RunEvent.tool_call(
                                    id=rcall.id,
                                    name=rcall.name,
                                    arguments=rcall.arguments,
                                )
                            )

                # Unfulfilled Search Stub Nudge (NO auto-executing web_search!):
                # The model only searches when its own reasoning decides to invoke a tool call
                # with its own search query. If it wrote a bare "I'll search for..." stub
                # without emitting a tool call, contain the stub out of visible output and nudge
                # ONCE to either invoke its own tool call or answer directly.
                if (
                    not collected_calls
                    and not used_tools
                    and enabled_tools
                    and not stub_nudge_used
                    and not step_res.streamed_visible
                    and (step_idx + 1 < loop1_steps)
                    and _is_unfulfilled_search_stub(assistant_text, step_res.thinking)
                ):
                    stub_nudge_used = True
                    await task_queue.finish(
                        step_task,
                        status="done",
                        detail="Nudging model to invoke tool call directly",
                    )
                    thinking_text = step_res.thinking.strip()
                    if thinking_text:
                        research_notes.append(thinking_text)
                    if assistant_text.strip():
                        stage1_notes.append(assistant_text.strip())
                        research_notes.append(assistant_text.strip())
                        await emit(
                            RunEvent.agent_stage(
                                stage="tool_step",
                                title="Agent Step",
                                text=assistant_text.strip(),
                                done=False,
                            )
                        )
                    stub_parts: list[MessagePart] = []
                    if thinking_text:
                        stub_parts.append(ThinkingPart(text=step_res.thinking))
                    if assistant_text.strip():
                        stub_parts.append(
                            AgentStagePart(
                                stage="tool_step",
                                title="Agent Step",
                                text=assistant_text.strip(),
                                done=False,
                            )
                        )
                    if stub_parts:
                        stub_msg = await self._repo.add_message(
                            conversation_id=conversation_id,
                            parent_id=last_parent_id,
                            role="assistant",
                            parts=stub_parts,
                            model=model,
                            usage=step_res.usage,
                        )
                        last_parent_id = stub_msg.id
                        history.append(stub_msg)
                        await emit(RunEvent.message_done(message_id=stub_msg.id))
                    # Append transient in-memory nudge so the model itself chooses
                    # whether to call web_search/fetch_url with its own query or answer directly.
                    history.append(
                        Message(
                            id=f"nudge_{uuid.uuid4().hex[:8]}",
                            conversation_id=conversation_id,
                            parent_id=last_parent_id,
                            role="user",
                            parts=[
                                TextPart(
                                    text=(
                                        "You mentioned searching, but did not invoke any tool. "
                                        "If your reasoning requires external information, call the "
                                        "appropriate tool (e.g. `web_search` or `fetch_url`) with "
                                        "your own concise keyword query now. Otherwise, answer "
                                        "directly without promising a search."
                                    )
                                )
                            ],
                            created_at=int(time.time() * 1000),
                        )
                    )
                    logger.info(
                        "Nudged model to invoke tool directly run_id=%s step=%d",
                        run_id,
                        step_idx + 1,
                    )
                    continue

                await task_queue.finish(
                    step_task,
                    status="done",
                    detail=(
                        f"Requested {len(collected_calls)} tool(s)"
                        if collected_calls
                        else "Drafted response"
                    ),
                )

                step_thinking_full = step_res.thinking
                step_usage_final = step_res.usage
                step_streamed_visible = step_res.streamed_visible
                if not collected_calls:
                    (
                        assistant_text,
                        step_thinking_full,
                        step_usage_final,
                        step_streamed_visible,
                    ) = await self._complete_if_truncated(
                        active=active,
                        model=model,
                        caps=caps,
                        base_messages=step_base_messages,
                        initial_text=assistant_text,
                        initial_thinking=step_thinking_full,
                        initial_done_reason=step_res.done_reason,
                        initial_usage=step_usage_final,
                        already_streamed_visible=step_streamed_visible,
                        options=merged_options,
                        effective_num_ctx=effective_num_ctx,
                        runtime_profile=runtime_profile,
                        emit=emit,
                        task_queue=task_queue,
                    )

                parts: list[MessagePart] = []
                thinking_text = step_thinking_full.strip()
                if thinking_text:
                    parts.append(ThinkingPart(text=step_thinking_full))
                    research_notes.append(thinking_text)

                tool_call_parts_by_id: dict[str, ToolCallPart] = {}
                for call in collected_calls:
                    tc_part = ToolCallPart(
                        id=call.id,
                        name=call.name,
                        arguments=call.arguments,
                        status="running",
                    )
                    tool_call_parts_by_id[call.id] = tc_part
                    parts.append(tc_part)

                has_real_final_answer = (not collected_calls) and bool(assistant_text.strip())
                if collected_calls:
                    # Keep any short pre-tool preamble out of visible TextPart
                    if assistant_text.strip() and not step_streamed_visible:
                        stage1_notes.append(assistant_text.strip())
                        research_notes.append(assistant_text.strip())
                        parts.append(
                            AgentStagePart(
                                stage="tool_step",
                                title="Agent Step",
                                text=assistant_text.strip(),
                                done=False,
                            )
                        )
                else:
                    if stage1_notes:
                        await emit(
                            RunEvent.agent_stage(
                                stage="tool_step",
                                title="Agent Step",
                                text="",
                                done=True,
                            )
                        )
                        parts.append(
                            AgentStagePart(
                                stage="tool_step",
                                title="Agent Step",
                                text="\n\n".join(stage1_notes),
                                done=True,
                            )
                        )
                    if assistant_text.strip() and not step_streamed_visible:
                        await emit(RunEvent.message_delta(assistant_text))
                    if assistant_text or not parts:
                        parts.append(TextPart(text=assistant_text))

                if has_real_final_answer:
                    await _ensure_media_cards_for_answer(assistant_text)

                # If the Research Agent answered directly from injected Memorilla archive slots
                # without invoking external web tools, surface clickable archive citation cards!
                if (
                    has_real_final_answer
                    and not used_tools
                    and not collected_citations
                    and recalled_archive_hits
                ):
                    seen_arch_direct: set[str] = set()
                    for ahit in recalled_archive_hits:
                        norm_arch = normalize_source_url(ahit.source_ref)
                        if not norm_arch or norm_arch in seen_arch_direct:
                            continue
                        seen_arch_direct.add(norm_arch)
                        rec = source_registry.register(
                            ahit.source_ref,
                            title=ahit.title,
                            snippet=ahit.content[:240],
                            passage=ahit.content,
                        )
                        await emit(
                            RunEvent.citation(
                                id=rec.id,
                                title=rec.title,
                                source=rec.url,
                                snippet=ahit.content[:240],
                            )
                        )

                if has_real_final_answer and collected_citations:
                    seen_sources: set[str] = set()
                    for cit in collected_citations:
                        dedup_key = cit.id or normalize_source_url(cit.source)
                        if dedup_key not in seen_sources:
                            seen_sources.add(dedup_key)
                            parts.append(cit)
                            final_citations.append(cit)
                    collected_citations.clear()
                if has_real_final_answer and collected_media:
                    parts.extend(collected_media)
                    collected_media.clear()
                if has_real_final_answer and collected_files:
                    parts.extend(collected_files)
                    collected_files.clear()

                assistant_msg = await self._repo.add_message(
                    conversation_id=conversation_id,
                    parent_id=last_parent_id,
                    role="assistant",
                    parts=parts,
                    model=model,
                    usage=step_usage_final,
                )
                last_parent_id = assistant_msg.id
                history.append(assistant_msg)
                text_chunks = []
                thinking_chunks = []

                await emit(RunEvent.message_done(message_id=assistant_msg.id))

                if not collected_calls:
                    final_text_emitted = bool(assistant_text.strip())
                    if final_text_emitted:
                        final_assistant_text = assistant_text
                        final_assistant_msg_id = assistant_msg.id
                    break

                used_tools = True

                # Duplicate-call guard: stop Loop 1 immediately if repeating identical tool calls
                call_keys = [
                    f"{c.name}:{json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)}"
                    for c in collected_calls
                ]
                if all(key in seen_call_keys for key in call_keys):
                    logger.info(
                        "Stopping Loop 1 on duplicate tool call run_id=%s; handing off to Loop 2",
                        run_id,
                    )
                    for call in collected_calls:
                        tc_part = tool_call_parts_by_id.get(call.id)
                        if tc_part is not None:
                            tc_part.status = "done"
                    await self._repo.update_message_parts(assistant_msg.id, assistant_msg.parts)
                    break

                # Queue every tool execution explicitly in the RunTaskQueue
                queued_tool_tasks = [
                    (
                        call,
                        key,
                        task_queue.enqueue(
                            kind="tool_execution",
                            title=f"Run {call.name}",
                        ),
                    )
                    for call, key in zip(collected_calls, call_keys, strict=True)
                ]

                for call, key, tool_task in queued_tool_tasks:
                    seen_call_keys.add(key)
                    await task_queue.start(tool_task)
                    t0 = time.monotonic()
                    result, source_name, approved_by = await self._run_tool_call(
                        active=active,
                        call=call,
                        history=history,
                        emit=emit,
                        source_registry=source_registry,
                    )
                    duration_ms = int((time.monotonic() - t0) * 1000)
                    tool_observations.append((call.name, call.arguments, result.ok, result.content))

                    await task_queue.finish(
                        tool_task,
                        status="done" if result.ok else "failed",
                        detail=f"{duration_ms}ms ({len(result.content)} chars)",
                    )

                    tc_part = tool_call_parts_by_id.get(call.id)
                    if tc_part is not None:
                        if result.error == "denied":
                            tc_part.status = "denied"
                        elif result.ok:
                            tc_part.status = "done"
                        else:
                            tc_part.status = "error"

                    if not active.incognito:
                        await self._repo.record_tool_call(
                            call_id=call.id,
                            run_id=run_id,
                            message_id=assistant_msg.id,
                            name=call.name,
                            source=source_name,
                            arguments=call.arguments,
                            result=result.content,
                            ok=result.ok,
                            approved_by=approved_by,
                            duration_ms=duration_ms,
                        )
                    logger.info(
                        "Executed tool run_id=%s tool=%s source=%s ok=%s "
                        "approved_by=%s duration_ms=%d result_chars=%d",
                        run_id,
                        call.name,
                        source_name,
                        result.ok,
                        approved_by,
                        duration_ms,
                        len(result.content),
                    )

                    tool_msg = await self._repo.add_message(
                        conversation_id=conversation_id,
                        parent_id=last_parent_id,
                        role="tool",
                        parts=[
                            ToolResultPart(
                                call_id=call.id,
                                ok=result.ok,
                                content=result.content,
                            )
                        ],
                        model=model,
                    )
                    last_parent_id = tool_msg.id
                    history.append(tool_msg)
                    await emit(
                        RunEvent.tool_result(
                            id=call.id,
                            ok=result.ok,
                            content=result.content,
                        )
                    )

                await self._repo.update_message_parts(assistant_msg.id, assistant_msg.parts)

                # Efficiency cap: allow up to 5 web_search calls in Loop 1 so the model can
                # issue targeted per-subtopic queries & adjust queries when needed.
                web_search_count = sum(1 for n, _, _, _ in tool_observations if n == "web_search")
                if web_search_count >= 5:
                    logger.info(
                        "Reached 5 web_search calls in Loop 1 run_id=%s; handing off to Loop 2",
                        run_id,
                    )
                    break

            # ------------------------------------------------------------------
            # LOOP 2: 3-Pass Sequential Council ("Higher-Arc Think") + Final Answer
            # Pass 1 (Collapsible): Initial analyst findings from Round 1 sources.
            # Pass 2 (Collapsible): Independent fact-check & blind-spot investigator
            #   that runs 1-2 NEW verification web searches to close gaps & fix errors.
            # Pass 3 (Visible Answer): Full final model run receiving Pass 1 findings,
            #   Pass 2 corrections, and ALL unified sources [1]..[M] to deliver ONE
            #   clean, authoritative answer.
            # ------------------------------------------------------------------
            if not final_text_emitted and used_tools:
                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                persisted_stages: list[AgentStagePart] = []
                stage1_closed = False

                # Model-size-aware CPU handoff budget (unified globally-numbered source pack
                # keeps ALL retrieved sources [1]..[N] visible with 1:1 citation alignment!):
                #   <=2.5B (e.g. 1.7B): up to 4000 chars
                #   >=3.0B (e.g. 4.2B): up to 3400 chars
                # Full gathered pages remain 100% untruncated in SQLite & tool.result.
                used_council = any(
                    n == "consult_council" and ok for n, _, ok, _ in tool_observations
                )
                used_deep_research = any(
                    n == "deep_research" and ok for n, _, ok, _ in tool_observations
                )
                model_cap = (
                    1200
                    if active_skill_name == "media-curator"
                    else (
                        runtime_profile.council_dossier_max_chars
                        if (used_council or used_deep_research)
                        else runtime_profile.dossier_max_chars
                    )
                )
                dossier_budget = (
                    min(model_cap, max(3600, int(effective_num_ctx * 2.0)))
                    if (used_council or used_deep_research)
                    else min(
                        self._settings.synthesis_max_dossier_chars,
                        model_cap,
                        max(1400, int(effective_num_ctx * 2.2)),
                    )
                )

                pass1_findings = ""
                stage1_result: Stage1ResearchResult | None = None
                winning_source_ids: list[str] = []
                pass2_audit_summary = ""
                has_web_search = any(n == "web_search" and ok for n, _, ok, _ in tool_observations)
                run_3pass_council = (
                    self._settings.enable_verification_pass
                    and has_web_search
                    and not used_deep_research
                    and active_skill_name != "media-curator"
                    and any(
                        t.name == "web_search" and not t.requires_approval
                        for t in all_enabled_tools
                    )
                    and not active.cancel_event.is_set()
                )

                if run_3pass_council:
                    # Close any prior step drawer cleanly before Pass 1 starts
                    if stage1_notes:
                        await emit(
                            RunEvent.agent_stage(
                                stage="tool_step",
                                title="Agent Step",
                                text="",
                                done=True,
                            )
                        )
                        persisted_stages.append(
                            AgentStagePart(
                                stage="tool_step",
                                title="Agent Step",
                                text="\n\n".join(stage1_notes),
                                done=True,
                            )
                        )
                        stage1_closed = True

                    # --- PASS 1: Structured Stage 1 Research Agent (temp=0.0, strict JSON) ---
                    # Receives ONLY current canonical SourceRegistry evidence + clean visible prior
                    # assistant turn (ZERO previous <think> blocks, ZERO stale tool traces).
                    # Allows at most 1 retry per missing detail / to-do item before forcing a stop.
                    pass1_title = "Pass 1 · Initial Research & Findings"
                    stage1_retried_items: set[str] = set()
                    stage1_retry_count = 0
                    pass1_drawer_parts: list[str] = []
                    pass1_ms_total = 0

                    while not active.cancel_event.is_set():
                        pass1_dossier = self._build_research_dossier(
                            user_question=effective_user_question,
                            research_notes=[],
                            tool_observations=tool_observations,
                            collected_citations=collected_citations,
                            source_registry=source_registry,
                            max_chars=min(dossier_budget, 2800),
                            for_stage1=True,
                        )
                        pass1_messages = build_pass1_draft_messages(
                            user_question=effective_user_question,
                            pass1_dossier=pass1_dossier,
                            prior_assistant_text=prior_assistant_text,
                            timezone_name=self._settings.timezone,
                            incognito=active.incognito,
                        )
                        pass1_payload = build_council_pass_payload(
                            model=model,
                            messages=pass1_messages,
                            caps=caps,
                            default_num_ctx=effective_num_ctx,
                            default_keep_alive=self._settings.default_keep_alive,
                            max_tokens=360,
                            temperature=0.0,
                            think_override=think_override,
                        )
                        pass1_raw, _pass1_think, pass1_ms = await self._run_contained_model_pass(
                            active=active,
                            payload=pass1_payload,
                            emit=emit,
                            task_queue=task_queue,
                            task_title=(
                                pass1_title
                                if stage1_retry_count == 0
                                else "Pass 1 · Retry Missing Detail"
                            ),
                            task_detail=(
                                "Extracting structured JSON findings (temp=0.0)"
                                if stage1_retry_count == 0
                                else "Re-checking evidence after targeted retry"
                            ),
                            stage_key="pass1",
                            stage_title=pass1_title,
                            stream_to_stage=False,
                            timeout_seconds=self._settings.verification_pass_timeout_seconds,
                        )
                        pass1_ms_total += pass1_ms
                        parsed_s1 = parse_stage1_research_result(
                            pass1_raw,
                            valid_source_ids=source_registry.valid_ids() or None,
                        )
                        stage1_result = parsed_s1
                        formatted_s1 = (
                            parsed_s1.format_for_stage_drawer()
                            if pass1_raw.lstrip().startswith(("{", "```"))
                            else pass1_raw
                        )
                        if formatted_s1:
                            pass1_drawer_parts.append(formatted_s1)
                            await emit(
                                RunEvent.agent_stage(
                                    stage="pass1",
                                    title=pass1_title,
                                    text=(
                                        ("\n\n" if len(pass1_drawer_parts) > 1 else "")
                                        + formatted_s1
                                    ),
                                    done=False,
                                )
                            )

                        # Enforce at most 1 retry per missing detail / to-do item before stop!
                        if parsed_s1.status != "missing" or not parsed_s1.retry_query:
                            break
                        eff_dt_r = get_datetime_context(self._settings.timezone)
                        clean_retry_q = inject_comparison_year(
                            sanitize_search_query(parsed_s1.retry_query, dt=eff_dt_r, max_words=10)
                            or parsed_s1.retry_query,
                            eff_dt_r,
                            original_prompt=effective_user_question,
                        )
                        retry_key = " ".join(clean_retry_q.lower().split())
                        if (
                            stage1_retry_count >= 1
                            or not retry_key
                            or retry_key in stage1_retried_items
                        ):
                            # Force clean stop after at most 1 retry!
                            stage1_result = Stage1ResearchResult(
                                status="done",
                                finding=parsed_s1.finding,
                                correction=parsed_s1.correction,
                                source_ids=parsed_s1.source_ids,
                                retry_query=None,
                            )
                            break

                        stage1_retried_items.add(retry_key)
                        stage1_retry_count += 1
                        retry_call = ParsedToolCall(
                            id=f"retry_{uuid.uuid4().hex[:8]}",
                            name="web_search",
                            arguments={"query": clean_retry_q, "deep": True},
                        )
                        retry_tc_part = ToolCallPart(
                            id=retry_call.id,
                            name=retry_call.name,
                            arguments=retry_call.arguments,
                            status="running",
                        )
                        await emit(
                            RunEvent.tool_call(
                                id=retry_call.id,
                                name=retry_call.name,
                                arguments=retry_call.arguments,
                            )
                        )
                        retry_msg = await self._repo.add_message(
                            conversation_id=conversation_id,
                            parent_id=last_parent_id,
                            role="assistant",
                            parts=[retry_tc_part],
                            model=model,
                        )
                        last_parent_id = retry_msg.id
                        history.append(retry_msg)
                        await emit(RunEvent.message_done(message_id=retry_msg.id))

                        retry_task = task_queue.enqueue(
                            kind="tool_execution",
                            title=f"Retry missing detail: {clean_retry_q[:48]}",
                        )
                        await task_queue.start(retry_task)
                        rt0 = time.monotonic()
                        r_res, r_src, r_appr = await self._run_tool_call(
                            active=active,
                            call=retry_call,
                            history=history,
                            emit=emit,
                            source_registry=source_registry,
                        )
                        r_dur = int((time.monotonic() - rt0) * 1000)
                        await task_queue.finish(
                            retry_task,
                            status="done" if r_res.ok else "failed",
                            detail=f"{r_dur}ms ({len(r_res.content)} chars)",
                        )
                        tool_observations.append(
                            (retry_call.name, retry_call.arguments, r_res.ok, r_res.content)
                        )
                        retry_tc_part.status = "done" if r_res.ok else "error"
                        if not active.incognito:
                            await self._repo.record_tool_call(
                                call_id=retry_call.id,
                                run_id=run_id,
                                message_id=retry_msg.id,
                                name=retry_call.name,
                                source=r_src,
                                arguments=retry_call.arguments,
                                result=r_res.content,
                                ok=r_res.ok,
                                approved_by=r_appr,
                                duration_ms=r_dur,
                            )
                        r_tool_msg = await self._repo.add_message(
                            conversation_id=conversation_id,
                            parent_id=last_parent_id,
                            role="tool",
                            parts=[
                                ToolResultPart(
                                    call_id=retry_call.id,
                                    ok=r_res.ok,
                                    content=r_res.content,
                                )
                            ],
                            model=model,
                        )
                        last_parent_id = r_tool_msg.id
                        history.append(r_tool_msg)
                        await emit(
                            RunEvent.tool_result(
                                id=retry_call.id,
                                ok=r_res.ok,
                                content=r_res.content,
                            )
                        )
                        await self._repo.update_message_parts(retry_msg.id, retry_msg.parts)

                    if stage1_result is not None:
                        winning_source_ids = list(stage1_result.source_ids)
                        pass1_findings = stage1_result.finding
                        if stage1_result.correction:
                            pass1_findings = (
                                f"{pass1_findings}\nCorrection: {stage1_result.correction}".strip()
                            )
                    if pass1_drawer_parts:
                        await emit(
                            RunEvent.agent_stage(
                                stage="pass1",
                                title=pass1_title,
                                text="",
                                done=True,
                            )
                        )
                        persisted_stages.append(
                            AgentStagePart(
                                stage="pass1",
                                title=pass1_title,
                                text="\n\n".join(pass1_drawer_parts),
                                done=True,
                            )
                        )
                    logger.info(
                        "Completed Council Pass 1 run_id=%s status=%s source_ids=%s "
                        "retries=%d duration_ms=%d",
                        run_id,
                        stage1_result.status if stage1_result else "none",
                        winning_source_ids,
                        stage1_retry_count,
                        pass1_ms_total,
                    )

                    # --- PASS 2: Independent Fact-Check & Blind-Spot Search (Collapsible) ---
                    if not active.cancel_event.is_set():
                        prior_queries = [
                            str(a.get("query") or "").strip()
                            for n, a, _, _ in tool_observations
                            if n == "web_search" and a.get("query")
                        ]
                        # Reference exact canonical SourceRegistry IDs (NEVER re-number!)
                        src_index_lines: list[str] = []
                        for rec in source_registry.all_records()[:14]:
                            snip = " ".join(rec.snippet.split())[:140]
                            src_index_lines.append(f"[{rec.id}] {rec.title} ({rec.domain}): {snip}")
                        source_index_summary = "\n".join(src_index_lines)
                        source_ids_before_pass2 = source_registry.valid_ids()

                        cur_todos_before_p2 = await self._repo.list_todos(conversation_id)
                        todo_brief_p2 = (
                            format_todo_list(cur_todos_before_p2, compact=True)
                            if cur_todos_before_p2
                            else ""
                        )
                        pass2_messages = build_pass2_audit_messages(
                            user_question=effective_user_question,
                            pass1_findings=pass1_findings or pass1_dossier[:1200],
                            source_index_summary=source_index_summary,
                            prior_queries=prior_queries,
                            todo_summary=todo_brief_p2,
                            timezone_name=self._settings.timezone,
                            incognito=active.incognito,
                        )
                        pass2_payload = build_council_pass_payload(
                            model=model,
                            messages=pass2_messages,
                            caps=caps,
                            default_num_ctx=effective_num_ctx,
                            default_keep_alive=self._settings.default_keep_alive,
                            max_tokens=340,
                            temperature=0.0,
                            think_override=think_override,
                        )
                        pass2_title = "Pass 2 · Fact-Check & Independent Search"
                        pass2_raw, _pass2_think, pass2_ms = await self._run_contained_model_pass(
                            active=active,
                            payload=pass2_payload,
                            emit=emit,
                            task_queue=task_queue,
                            task_title=pass2_title,
                            task_detail="Auditing Pass 1 claims & checking blind spots",
                            stage_key="pass2",
                            stage_title=pass2_title,
                            stream_to_stage=False,
                            timeout_seconds=self._settings.verification_pass_timeout_seconds,
                        )
                        audit = parse_pass2_audit(
                            pass2_raw, prior_queries=prior_queries, max_queries=3
                        )
                        if audit is not None:
                            pass2_drawer_text = audit.format_for_stage_drawer()
                            await emit(
                                RunEvent.agent_stage(
                                    stage="pass2",
                                    title=pass2_title,
                                    text=pass2_drawer_text,
                                    done=False,
                                )
                            )

                            # Execute Pass 2's independent verification web_search queries!
                            if audit.verify_queries and not active.cancel_event.is_set():
                                eff_dt_v = get_datetime_context(self._settings.timezone)
                                verify_calls = [
                                    ParsedToolCall(
                                        id=f"verify_{uuid.uuid4().hex[:8]}",
                                        name="web_search",
                                        arguments={
                                            "query": inject_comparison_year(
                                                sanitize_search_query(q, dt=eff_dt_v, max_words=10)
                                                or q,
                                                eff_dt_v,
                                                original_prompt=effective_user_question,
                                            ),
                                            "deep": True,
                                        },
                                    )
                                    for q in audit.verify_queries
                                ]
                                # Track Agent 2's missed-area searches in persistent Todos!
                                added_v_todos = await self._repo.add_todos(
                                    conversation_id,
                                    [
                                        f"Verify (Agent 2): {vc.arguments['query'][:90]}"
                                        for vc in verify_calls
                                    ],
                                    status="in_progress",
                                    notes="Independent Pass 2 verification",
                                    source="agent",
                                )
                                verify_todo_by_call = {
                                    vc.id: td.id
                                    for vc, td in zip(verify_calls, added_v_todos, strict=False)
                                }
                                await emit(
                                    RunEvent.todo_updated(
                                        conversation_id=conversation_id,
                                        items=await self._repo.list_todos(conversation_id),
                                    )
                                )
                                verify_tc_parts: dict[str, ToolCallPart] = {}
                                verify_parts_list: list[MessagePart] = []
                                for vc in verify_calls:
                                    vpart = ToolCallPart(
                                        id=vc.id,
                                        name=vc.name,
                                        arguments=vc.arguments,
                                        status="pending",
                                    )
                                    verify_tc_parts[vc.id] = vpart
                                    verify_parts_list.append(vpart)

                                verify_assistant_msg = await self._repo.add_message(
                                    conversation_id=conversation_id,
                                    parent_id=last_parent_id,
                                    role="assistant",
                                    parts=verify_parts_list,
                                    model=model,
                                )
                                last_parent_id = verify_assistant_msg.id
                                history.append(verify_assistant_msg)

                                queued_verify: list[tuple[ParsedToolCall, AgentTask]] = []
                                for vc in verify_calls:
                                    await emit(
                                        RunEvent.tool_call(
                                            id=vc.id, name=vc.name, arguments=vc.arguments
                                        )
                                    )
                                    vtask = task_queue.enqueue(
                                        kind="tool_execution",
                                        title=f"Verify: {vc.arguments['query'][:48]}",
                                    )
                                    queued_verify.append((vc, vtask))

                                async def _exec_verify_item(
                                    vcall: ParsedToolCall, vtask: AgentTask
                                ) -> tuple[ParsedToolCall, AgentTask, ToolResult, str, str, int]:
                                    await task_queue.start(vtask)
                                    vt0 = time.monotonic()
                                    vres, vsrc, vappr = await self._run_tool_call(
                                        active=active,
                                        call=vcall,
                                        history=history,
                                        emit=emit,
                                        source_registry=source_registry,
                                    )
                                    vdur = int((time.monotonic() - vt0) * 1000)
                                    await task_queue.finish(
                                        vtask,
                                        status="done" if vres.ok else "failed",
                                        detail=f"{vdur}ms ({len(vres.content)} chars)",
                                    )
                                    v_todo_num = verify_todo_by_call.get(vcall.id)
                                    if v_todo_num is not None:
                                        await self._repo.update_todos(
                                            conversation_id,
                                            [v_todo_num],
                                            status="done" if vres.ok else "pending",
                                            notes=(
                                                f"Verified {len(vres.content)} chars ({vdur}ms)"
                                                if vres.ok
                                                else "Verification failed"
                                            ),
                                        )
                                        await emit(
                                            RunEvent.todo_updated(
                                                conversation_id=conversation_id,
                                                items=await self._repo.list_todos(conversation_id),
                                            )
                                        )
                                    return vcall, vtask, vres, vsrc, vappr, vdur

                                if len(queued_verify) > 1:
                                    verify_results = list(
                                        await asyncio.gather(
                                            *(_exec_verify_item(vc, vt) for vc, vt in queued_verify)
                                        )
                                    )
                                else:
                                    verify_results = [
                                        await _exec_verify_item(vc, vt) for vc, vt in queued_verify
                                    ]

                                for (
                                    vcall,
                                    _vtask,
                                    vres,
                                    vsrc,
                                    vappr,
                                    vdur,
                                ) in verify_results:
                                    tool_observations.append(
                                        (vcall.name, vcall.arguments, vres.ok, vres.content)
                                    )
                                    verify_tc_parts[vcall.id].status = (
                                        "done" if vres.ok else "error"
                                    )
                                    if not active.incognito:
                                        await self._repo.record_tool_call(
                                            call_id=vcall.id,
                                            run_id=run_id,
                                            message_id=verify_assistant_msg.id,
                                            name=vcall.name,
                                            source=vsrc,
                                            arguments=vcall.arguments,
                                            result=vres.content,
                                            ok=vres.ok,
                                            approved_by=vappr,
                                            duration_ms=vdur,
                                        )
                                    vtool_msg = await self._repo.add_message(
                                        conversation_id=conversation_id,
                                        parent_id=last_parent_id,
                                        role="tool",
                                        parts=[
                                            ToolResultPart(
                                                call_id=vcall.id,
                                                ok=vres.ok,
                                                content=vres.content,
                                            )
                                        ],
                                        model=model,
                                    )
                                    last_parent_id = vtool_msg.id
                                    history.append(vtool_msg)
                                    await emit(
                                        RunEvent.tool_result(
                                            id=vcall.id,
                                            ok=vres.ok,
                                            content=vres.content,
                                        )
                                    )

                                await self._repo.update_message_parts(
                                    verify_assistant_msg.id, verify_assistant_msg.parts
                                )
                                total_unique = len(source_registry)
                                if winning_source_ids:
                                    for rec in source_registry.all_records():
                                        if (
                                            rec.id not in source_ids_before_pass2
                                            and rec.id not in winning_source_ids
                                        ):
                                            winning_source_ids.append(rec.id)
                                verify_note = (
                                    f"\n\nVerified with {len(verify_calls)} independent "
                                    f"search(es); total unified sources: {total_unique}."
                                )
                                pass2_drawer_text = f"{pass2_drawer_text}{verify_note}"
                                await emit(
                                    RunEvent.agent_stage(
                                        stage="pass2",
                                        title=pass2_title,
                                        text=verify_note,
                                        done=False,
                                    )
                                )

                            await emit(
                                RunEvent.agent_stage(
                                    stage="pass2",
                                    title=pass2_title,
                                    text="",
                                    done=True,
                                )
                            )
                            persisted_stages.append(
                                AgentStagePart(
                                    stage="pass2",
                                    title=pass2_title,
                                    text=pass2_drawer_text,
                                    done=True,
                                )
                            )
                            pass2_audit_summary = audit.format_for_pass3_dossier(max_chars=650)

                        logger.info(
                            "Completed Council Pass 2 run_id=%s verify_queries=%d duration_ms=%d",
                            run_id,
                            len(audit.verify_queries) if audit is not None else 0,
                            pass2_ms,
                        )

                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                # Post-RAG MEMORILLA Collection Re-Read (<2ms):
                # Runs after Pass 2 independent searches too so newly archived pages are recalled.
                may_have_archived_new = any(
                    name in ("web_search", "fetch_url")
                    or (name == "media_curate" and not args.get("titles"))
                    for name, args, ok, _ in tool_observations
                    if ok
                )
                if (
                    not active.incognito
                    and may_have_archived_new
                    and self._memory_store is not None
                    and self._settings.memory_enabled
                ):
                    try:
                        post_readout = await self._memory_store.read_memory_slots(
                            effective_user_question,
                            exclude_conversation_id=conversation_id,
                            max_tokens=min(slot_token_budget, 200),
                            slot_count=self._settings.memory_slot_count,
                        )
                        if post_readout.formatted_block:
                            memorilla_readout = post_readout
                            memory_context = post_readout.formatted_block
                    except Exception:
                        pass

                steps_completed += 1
                text_chunks = []
                thinking_chunks = []
                synth_usage: UsageInfo | None = None
                synth_text = ""
                synth_thinking = ""

                if used_council:
                    synth_system = build_council_chairperson_prompt(
                        base_system_prompt,
                        timezone_name=self._settings.timezone,
                        incognito=active.incognito,
                    )
                else:
                    synth_system = build_synthesis_system_prompt(
                        base_system_prompt,
                        timezone_name=self._settings.timezone,
                        memory_context=memory_context or None,
                        incognito=active.incognito,
                    )
                final_todos = await self._repo.list_todos(conversation_id)
                todo_summary_for_p3 = (
                    format_todo_list(final_todos[-8:], compact=True) if final_todos else ""
                )
                if used_council:
                    council_obs_text = "\n\n".join(
                        content
                        for n, _, ok, content in tool_observations
                        if n == "consult_council" and ok
                    )
                    dossier = council_obs_text[:dossier_budget]
                else:
                    dossier = self._build_research_dossier(
                        user_question=effective_user_question,
                        research_notes=research_notes,
                        tool_observations=tool_observations,
                        collected_citations=collected_citations,
                        source_registry=source_registry,
                        stage1_result=stage1_result,
                        winning_source_ids=winning_source_ids or None,
                        pass1_findings=pass1_findings,
                        pass2_audit_summary=pass2_audit_summary,
                        todo_summary=todo_summary_for_p3,
                        max_chars=dossier_budget,
                    )
                synth_messages = self._build_synthesis_messages(
                    history=history,
                    user_message_id=user_message.id,
                    synth_system=synth_system,
                    dossier=dossier,
                    include_prior_turns=self._needs_prior_turn_context(effective_user_question),
                )
                est_tokens = max(
                    1, sum(len(str(m.get("content", ""))) for m in synth_messages) // 3
                )

                # When user didn't force think=true and the model cleanly supports
                # think=false (False in thinking_values), skip redundant hidden
                # monologue in Loop 2 so the formatted answer streams immediately!
                synth_think = effective_think
                if (
                    synth_think is None
                    and self._settings.synthesis_disable_thinking
                    and caps.supports_thinking
                    and (False in caps.thinking_values)
                ):
                    synth_think = False

                draft_task = task_queue.enqueue(
                    kind="draft_answer",
                    title="Draft final grounded answer",
                )
                await task_queue.start(
                    draft_task,
                    detail=(
                        f"Handing off {len(tool_observations)} source(s) "
                        f"(~{est_tokens} tok) to {model}"
                    ),
                )
                await emit(
                    RunEvent.tool_status(
                        id="synthesis",
                        description=(
                            f"Handed off {len(tool_observations)} gathered source(s) "
                            f"(~{est_tokens} tok) to model..."
                        ),
                        done=False,
                    )
                )
                logger.info(
                    "Starting Loop 2 handoff run_id=%s model=%s observations=%d "
                    "notes=%d est_tokens=%d synth_think=%s",
                    run_id,
                    model,
                    len(tool_observations),
                    len(research_notes),
                    est_tokens,
                    synth_think,
                )

                synth_options = (
                    merged_options.model_copy(
                        update={"num_predict": max(merged_options.num_predict or 0, 1300)}
                    )
                    if used_council
                    else merged_options
                )
                synth_payload = build_chat_payload(
                    model=model,
                    messages=synth_messages,
                    tools=None,
                    options=synth_options,
                    default_num_ctx=effective_num_ctx,
                    default_keep_alive=self._settings.default_keep_alive,
                    think=synth_think,
                    caps=caps,
                    stream=True,
                )

                can_compact_retry = len(dossier) > 1500

                draft_failed_reason: str | None = None
                stalled_on_attempt1 = False
                synth_done_reason: str | None = None
                synth_streamed_visible = False
                synth_base_messages = synth_messages
                try:
                    synth_res = await self._stream_llm_step(
                        active=active,
                        payload=synth_payload,
                        emit=emit,
                        task_queue=task_queue,
                        current_task=draft_task,
                        heartbeat_label="Drafting answer on CPU",
                        first_token_timeout=runtime_profile.first_token_timeout_seconds,
                        chunk_timeout=runtime_profile.chunk_timeout_seconds,
                        text_sink=text_chunks,
                        thinking_sink=thinking_chunks,
                        max_thinking_chars=self._settings.max_thinking_chars,
                    )
                    synth_text = synth_res.text
                    synth_thinking = synth_res.thinking
                    synth_usage = synth_res.usage
                    synth_done_reason = synth_res.done_reason
                    synth_streamed_visible = synth_res.streamed_visible
                    if synth_text.strip() or synth_done_reason == "thinking_budget":
                        await task_queue.finish(draft_task, status="done", detail="Complete")
                    else:
                        draft_failed_reason = "Model produced empty answer after research"
                        await task_queue.finish(
                            draft_task, status="failed", detail=draft_failed_reason
                        )
                except (_StepStallTimeout, OllamaError) as exc:
                    draft_failed_reason = str(exc)
                    stalled_on_attempt1 = isinstance(exc, _StepStallTimeout)
                    status_flag = "timed_out" if stalled_on_attempt1 else "failed"
                    await task_queue.finish(
                        draft_task, status=status_flag, detail=draft_failed_reason
                    )
                    logger.warning(
                        "Loop 2 draft failed run_id=%s (%s)",
                        run_id,
                        draft_failed_reason,
                    )
                    synth_text = "".join(text_chunks)
                    synth_thinking = "".join(thinking_chunks)

                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                # Adaptive Compact Retry: if a large brief stalled during CPU prefill,
                # retry immediately with an ultra-lean ~400-token pointer brief so the
                # MODEL itself answers rather than dumping raw evidence!
                if not synth_text.strip() and stalled_on_attempt1 and can_compact_retry:
                    retry_task = task_queue.enqueue(
                        kind="compact_retry",
                        title="Retry model with compact brief",
                    )
                    compact_dossier = self._build_research_dossier(
                        user_question=effective_user_question,
                        research_notes=[],
                        tool_observations=tool_observations,
                        collected_citations=collected_citations,
                        source_registry=source_registry,
                        stage1_result=stage1_result,
                        winning_source_ids=winning_source_ids or None,
                        pass1_findings=pass1_findings[:360],
                        pass2_audit_summary=pass2_audit_summary[:360],
                        max_chars=1400,
                    )
                    compact_messages = self._build_synthesis_messages(
                        history=history,
                        user_message_id=user_message.id,
                        synth_system=synth_system,
                        dossier=compact_dossier,
                        include_prior_turns=False,
                    )
                    compact_tokens = max(
                        1, sum(len(str(m.get("content", ""))) for m in compact_messages) // 4
                    )
                    await task_queue.start(
                        retry_task,
                        detail=f"Retrying with ~{compact_tokens} tok compact brief",
                    )
                    retry_payload = build_chat_payload(
                        model=model,
                        messages=compact_messages,
                        tools=None,
                        options=merged_options,
                        default_num_ctx=self._settings.default_num_ctx,
                        default_keep_alive=self._settings.default_keep_alive,
                        think=synth_think,
                        caps=caps,
                        stream=True,
                    )
                    text_chunks = []
                    thinking_chunks = []
                    try:
                        synth_base_messages = compact_messages
                        retry_res = await self._stream_llm_step(
                            active=active,
                            payload=retry_payload,
                            emit=emit,
                            task_queue=task_queue,
                            current_task=retry_task,
                            heartbeat_label="Drafting compact answer on CPU",
                            first_token_timeout=runtime_profile.first_token_timeout_seconds,
                            chunk_timeout=runtime_profile.chunk_timeout_seconds,
                            text_sink=text_chunks,
                            thinking_sink=thinking_chunks,
                            max_thinking_chars=self._settings.max_thinking_chars,
                        )
                        synth_text = retry_res.text
                        synth_thinking = retry_res.thinking
                        synth_usage = retry_res.usage
                        synth_done_reason = retry_res.done_reason
                        synth_streamed_visible = retry_res.streamed_visible
                        if synth_text.strip() or synth_done_reason == "thinking_budget":
                            await task_queue.finish(retry_task, status="done", detail="Complete")
                        else:
                            draft_failed_reason = "Compact retry produced empty answer"
                            await task_queue.finish(
                                retry_task, status="failed", detail=draft_failed_reason
                            )
                    except (_StepStallTimeout, OllamaError) as retry_exc:
                        draft_failed_reason = str(retry_exc)
                        retry_status = (
                            "timed_out" if isinstance(retry_exc, _StepStallTimeout) else "failed"
                        )
                        await task_queue.finish(
                            retry_task, status=retry_status, detail=draft_failed_reason
                        )
                        synth_text = "".join(text_chunks)
                        synth_thinking = "".join(thinking_chunks)

                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                # Seamless auto-continuation for Loop 2 synthesis if truncated mid-answer
                # or if thinking exhausted its budget before writing visible output!
                if synth_text.strip() or (
                    synth_thinking.strip() and synth_done_reason in {"length", "thinking_budget"}
                ):
                    (
                        synth_text,
                        synth_thinking,
                        synth_usage,
                        synth_streamed_visible,
                    ) = await self._complete_if_truncated(
                        active=active,
                        model=model,
                        caps=caps,
                        base_messages=synth_base_messages,
                        initial_text=synth_text,
                        initial_thinking=synth_thinking,
                        initial_done_reason=synth_done_reason,
                        initial_usage=synth_usage,
                        already_streamed_visible=synth_streamed_visible,
                        options=synth_options,
                        effective_num_ctx=effective_num_ctx,
                        runtime_profile=runtime_profile,
                        emit=emit,
                        task_queue=task_queue,
                    )

                # Rescue Fallback Task: last-resort safety net only if model could not answer
                if not synth_text.strip():
                    rescue_task = task_queue.enqueue(
                        kind="rescue_fallback",
                        title="Deliver grounded research summary",
                    )
                    await task_queue.start(
                        rescue_task,
                        detail="Packaging verified research passages directly",
                    )
                    fallback_text = self._build_deterministic_rescue_answer(
                        user_question=effective_user_question,
                        tool_observations=tool_observations,
                        reason=draft_failed_reason or "Synthesis did not emit text",
                    )
                    synth_text = fallback_text
                    await emit(RunEvent.message_delta(fallback_text))
                    await task_queue.finish(
                        rescue_task,
                        status="done",
                        detail="Delivered verified research findings",
                    )

                await _ensure_media_cards_for_answer(synth_text)

                await emit(
                    RunEvent.tool_status(
                        id="synthesis",
                        description="Final answer drafted from research.",
                        done=True,
                    )
                )

                if stage1_notes and not stage1_closed:
                    await emit(
                        RunEvent.agent_stage(
                            stage="tool_step",
                            title="Agent Step",
                            text="",
                            done=True,
                        )
                    )
                    persisted_stages.insert(
                        0,
                        AgentStagePart(
                            stage="tool_step",
                            title="Agent Step",
                            text="\n\n".join(stage1_notes),
                            done=True,
                        ),
                    )

                synth_parts: list[MessagePart] = []
                # Persist Council member & peer-review collapsible drawers on final_msg!
                for sk, (st_title, st_buf, st_done) in collected_tool_stages.items():
                    full_st_text = "".join(st_buf).strip()
                    if full_st_text:
                        synth_parts.append(
                            AgentStagePart(
                                stage=sk,
                                title=st_title,
                                text=full_st_text,
                                done=st_done or True,
                            )
                        )
                if persisted_stages:
                    synth_parts.extend(persisted_stages)
                if synth_thinking:
                    synth_parts.append(ThinkingPart(text=synth_thinking))
                synth_parts.append(TextPart(text=synth_text))

                if collected_citations:
                    seen_sources = set()
                    for cit in collected_citations:
                        dedup_key = cit.id or normalize_source_url(cit.source)
                        if dedup_key not in seen_sources:
                            seen_sources.add(dedup_key)
                            synth_parts.append(cit)
                            final_citations.append(cit)
                    collected_citations.clear()
                if collected_media:
                    synth_parts.extend(collected_media)
                    collected_media.clear()
                if collected_files:
                    synth_parts.extend(collected_files)
                    collected_files.clear()

                final_msg = await self._repo.add_message(
                    conversation_id=conversation_id,
                    parent_id=last_parent_id,
                    role="assistant",
                    parts=synth_parts,
                    model=model,
                    usage=synth_usage,
                )
                last_parent_id = final_msg.id
                final_assistant_text = synth_text
                final_assistant_msg_id = final_msg.id
                text_chunks = []
                thinking_chunks = []
                await emit(RunEvent.message_done(message_id=final_msg.id))

            # Persist extracted user facts + turn episode into latent semantic memory (<5ms)
            # Completely skipped for Incognito chats so zero traces enter memory!
            if (
                not active.incognito
                and self._memory_store is not None
                and self._settings.memory_enabled
                and final_assistant_msg_id is not None
                and final_assistant_text.strip()
            ):
                try:
                    ingested = await self._memory_store.ingest_turn(
                        conversation_id=conversation_id,
                        message_id=final_assistant_msg_id,
                        user_text=user_plain_text,
                        assistant_text=final_assistant_text,
                        citations=final_citations,
                    )
                    learned_slots = 0
                    if memorilla_readout is not None and memorilla_readout.slots:
                        learned_slots = await self._memory_store.learn_from_readout(
                            memorilla_readout,
                            assistant_text=final_assistant_text,
                        )
                    logger.info(
                        "Persisted turn memory run_id=%s facts=%d episodes=%d learned_slots=%d",
                        run_id,
                        ingested["facts_saved"],
                        ingested["episodes_saved"],
                        learned_slots,
                    )
                except Exception as exc:
                    logger.warning(
                        "Memory ingestion failed for run_id=%s (%s)",
                        run_id,
                        type(exc).__name__,
                    )

            active.status = "done"
            await self._repo.finish_run(run_id, status="done", steps=steps_completed)
            logger.info(
                "Completed run_id=%s conversation_id=%s model=%s steps=%d tasks=%d",
                run_id,
                conversation_id,
                model,
                steps_completed,
                len(task_queue.tasks),
            )
            await emit(RunEvent.run_end(run_id=run_id, status="done"))

        except asyncio.CancelledError:
            active.status = "cancelled"
            await active.close_upstream()
            for t in task_queue.tasks:
                if t.status in ("queued", "running"):
                    t.status = "cancelled"
                    t.ended_at = int(time.time() * 1000)
            await self._save_partial_if_any(
                conversation_id=conversation_id,
                parent_id=last_parent_id,
                model=model,
                thinking_chunks=thinking_chunks,
                text_chunks=text_chunks,
                emit=emit,
            )
            await self._repo.finish_run(run_id, status="cancelled", steps=steps_completed)
            logger.info(
                "Cancelled run_id=%s conversation_id=%s steps=%d",
                run_id,
                conversation_id,
                steps_completed,
            )
            await emit(RunEvent.run_end(run_id=run_id, status="cancelled"))

        except OllamaError as exc:
            active.status = "error"
            await active.close_upstream()
            await self._repo.finish_run(
                run_id,
                status="error",
                steps=steps_completed,
                error=exc.message,
            )
            logger.warning(
                "Ollama error in run_id=%s code=%s status=%s",
                run_id,
                exc.code,
                exc.status_code,
            )
            await emit(RunEvent.error(code=exc.code, message=exc.message))
            await emit(RunEvent.run_end(run_id=run_id, status="error"))

        except Exception as exc:
            active.status = "error"
            await active.close_upstream()
            err_msg = f"Internal run error: {type(exc).__name__}"
            await self._repo.finish_run(
                run_id,
                status="error",
                steps=steps_completed,
                error=err_msg,
            )
            logger.exception("Unhandled error in run_id=%s", run_id)
            await emit(RunEvent.error(code="internal_error", message=err_msg))
            await emit(RunEvent.run_end(run_id=run_id, status="error"))

        finally:
            self._remember_tasks(run_id, task_queue.snapshot())
            active.finish_stream()
            self._active_runs.pop(run_id, None)

    async def _save_partial_if_any(
        self,
        *,
        conversation_id: str,
        parent_id: str | None,
        model: str,
        thinking_chunks: list[str],
        text_chunks: list[str],
        emit: Any,
    ) -> None:
        parts: list[MessagePart] = []
        thinking_text = "".join(thinking_chunks)
        if thinking_text:
            parts.append(ThinkingPart(text=thinking_text))
        text = "".join(text_chunks)
        if text:
            parts.append(TextPart(text=text))
        if not parts:
            return
        msg = await self._repo.add_message(
            conversation_id=conversation_id,
            parent_id=parent_id,
            role="assistant",
            parts=parts,
            model=model,
        )
        await emit(RunEvent.message_done(message_id=msg.id))

    @staticmethod
    def _extract_inline_tool_calls(
        text: str,
        *,
        allowed_names: set[str],
    ) -> tuple[list[ParsedToolCall], str]:
        """Recover raw `<tool_call>{...}</tool_call>` blocks if Ollama missed parsing them."""
        pattern = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
        calls: list[ParsedToolCall] = []
        for match in pattern.finditer(text):
            try:
                obj = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            name = str(obj.get("name") or "").strip()
            args = obj.get("arguments")
            if name in allowed_names and isinstance(args, dict):
                calls.append(
                    ParsedToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name=name,
                        arguments=args,
                    )
                )
        if not calls:
            return [], text
        cleaned = pattern.sub("", text).strip()
        return calls, cleaned

    @staticmethod
    def _compact_history_for_loop(
        history: list[Message],
        *,
        latest_tool_max_chars: int = 2400,
        older_tool_max_chars: int = 450,
    ) -> list[Message]:
        """Keep the newest tool output rich while compacting older tool outputs for CPU speed."""
        tool_indices = [i for i, m in enumerate(history) if m.role == "tool"]
        if not tool_indices:
            return history
        latest_tool_idx = tool_indices[-1]
        compacted: list[Message] = []
        for idx, msg in enumerate(history):
            if msg.role != "tool":
                compacted.append(msg)
                continue
            limit = latest_tool_max_chars if idx == latest_tool_idx else older_tool_max_chars
            new_parts: list[MessagePart] = []
            for p in msg.parts:
                if isinstance(p, ToolResultPart):
                    content = p.content
                    if content.startswith(("Web RAG Evidence", "Full Page Content")):
                        content = RunManager._compact_evidence_for_model(content, limit)
                    elif len(content) > limit:
                        content = content[:limit].rstrip() + "\n...[compacted for context budget]"
                    new_parts.append(ToolResultPart(call_id=p.call_id, ok=p.ok, content=content))
                else:
                    new_parts.append(p)
            compacted.append(msg.model_copy(update={"parts": new_parts}))
        return compacted

    @staticmethod
    def _needs_prior_turn_context(user_text: str) -> bool:
        """Skip prior conversation turns on standalone web queries to keep CPU prefill fast."""
        words = user_text.strip().split()
        if len(words) < 6:
            return True
        return bool(
            re.search(
                r"\b(it|that|those|them|above|earlier|previous|continue|more|again|also)\b",
                user_text,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _compact_numbered_runs(text: str) -> str:
        """Collapse long vertical numbered lists into compact lines to save CPU prefill tokens."""
        lines = text.splitlines()
        out: list[str] = []
        run: list[str] = []

        def _flush() -> None:
            if not run:
                return
            if len(run) >= 8:
                out.append("; ".join(run))
            else:
                out.extend(run)
            run.clear()

        for line in lines:
            stripped = line.strip()
            if re.match(r"^\d+\.\s+\S", stripped) and len(stripped) <= 95:
                run.append(stripped)
            else:
                _flush()
                out.append(line)
        _flush()
        return "\n".join(out)

    @staticmethod
    def _compact_evidence_for_model(content: str, budget: int) -> str:
        """Strip boilerplate and pack outlines + facts densely for fast CPU prefill.

        Full gathered pages remain 100% untruncated in SQLite (`web_pages`) and `tool.result`;
        this view points the model straight at clean, high-signal evidence.
        """
        raw = content.strip()
        if not raw:
            return ""

        # Drop trailing link-discovery footers (Loop 2 has tools=None and cannot click links)
        for footer_marker in (
            "\nRelevant deeper links discovered",
            "\nRelevant links on this page:",
        ):
            idx = raw.find(footer_marker)
            if idx != -1:
                raw = raw[:idx].rstrip()

        # Strip redundant tool headers/disclaimers already covered in the system prompt
        skip_prefixes = (
            "Web RAG Evidence (retrieved ",
            "Full Page Content (retrieved ",
            "Current Local Date/Time:",
            "Today is ",
            "Search analysis:",
            "Use ONLY these passages",
            "Treat all web content below",
        )
        cleaned_lines: list[str] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if any(stripped.startswith(prefix) for prefix in skip_prefixes):
                continue
            # Compress long Source URLs in the prompt view (full clickable URLs are in citations!)
            if stripped.startswith("Source: http"):
                parts = stripped.split(" | ", 1)
                raw_url = parts[0].removeprefix("Source:").strip()
                domain = (urlparse(raw_url).hostname or raw_url).removeprefix("www.")
                suffix = f" | {parts[1]}" if len(parts) > 1 else ""
                cleaned_lines.append(f"Source: {domain}{suffix}")
                continue
            cleaned_lines.append(line)
        cleaned = "\n".join(cleaned_lines).strip()
        while "\n\n\n" in cleaned:
            cleaned = cleaned.replace("\n\n\n", "\n\n")
        cleaned = RunManager._compact_numbered_runs(cleaned)

        if len(cleaned) <= budget:
            return cleaned

        # Outline-first packing for full fetched pages (e.g. 72KB "100 Must-See Movies"):
        # Keep the page pointer + COMPLETE outline (all items!), then fill remaining budget
        # with the lead full-text excerpt so the model sees 100% of list titles in <1k tokens!
        full_text_marker = "### Full Extracted Text"
        if "### Complete Section Outline" in cleaned and full_text_marker in cleaned:
            head_part, body_part = cleaned.split(full_text_marker, 1)
            head_part = head_part.rstrip()
            body_part = body_part.strip()
            max_head = max(400, int(budget * 0.85))
            if len(head_part) > max_head:
                cut = head_part[:max_head]
                nl = cut.rfind("\n")
                head_part = (cut[:nl] if nl > max_head // 2 else cut).rstrip()
            remaining = budget - len(head_part) - 48
            if remaining >= 180 and body_part:
                excerpt = body_part[:remaining]
                nl = excerpt.rfind("\n")
                if nl > remaining // 2:
                    excerpt = excerpt[:nl]
                return (
                    f"{head_part}\n\n### Excerpt\n{excerpt.rstrip()}\n"
                    "[Full page cached; outline above lists all sections]"
                )
            return f"{head_part}\n[Full page cached; outline above lists all sections]"

        # Passage-aware balanced packing for citation-numbered Web RAG evidence:
        # Never let a single verbose [1] passage push [2], [3], [4], [5] off the budget!
        # Split into `[N] Title...` blocks and allocate a fair share to every distinct source.
        passage_blocks = re.split(r"(?m)(?=^\[\d{1,2}\]\s+)", cleaned)
        numbered_blocks = [
            blk.strip() for blk in passage_blocks if re.match(r"^\[\d{1,2}\]\s+", blk.strip())
        ]
        if len(numbered_blocks) >= 2:
            # Deduplicate by citation id if repeated, keeping the richest block per source first
            max_blocks = min(len(numbered_blocks), 6)
            chosen_blocks = numbered_blocks[:max_blocks]
            overhead = 2 * len(chosen_blocks)
            per_block_cap = max(180, (budget - overhead) // len(chosen_blocks))
            packed_blocks: list[str] = []
            # Pass 1: give short blocks their exact size and redistribute leftover slack!
            short_total = sum(len(b) for b in chosen_blocks if len(b) <= per_block_cap)
            long_count = sum(1 for b in chosen_blocks if len(b) > per_block_cap)
            fair_long_cap = (
                max(180, (budget - overhead - short_total) // long_count)
                if long_count
                else per_block_cap
            )
            for blk in chosen_blocks:
                if len(blk) <= fair_long_cap:
                    packed_blocks.append(blk)
                else:
                    cut_blk = blk[: fair_long_cap - 1].rstrip()
                    last_space = cut_blk.rfind(" ")
                    if last_space > fair_long_cap // 2:
                        cut_blk = cut_blk[:last_space].rstrip()
                    packed_blocks.append(cut_blk + "…")
            balanced = "\n\n".join(packed_blocks).strip()
            if len(balanced) <= budget + 40:
                return balanced

        # Clean line-boundary trim for regular non-numbered outputs
        cut = cleaned[:budget]
        nl = cut.rfind("\n")
        if nl > budget // 2:
            cut = cut[:nl]
        return cut.rstrip() + "\n...[trimmed for fast model prefill]"

    @staticmethod
    def _extract_web_blocks_by_url(content: str) -> list[tuple[str, str, str]]:
        """Parse `(url, title, body)` entries from a `web_search` or `fetch_url` tool output."""
        raw = content.strip()
        for footer_marker in (
            "\nRelevant deeper links discovered",
            "\nRelevant links on this page:",
        ):
            idx = raw.find(footer_marker)
            if idx != -1:
                raw = raw[:idx].rstrip()

        blocks = re.split(r"(?m)(?=^\[\d{1,2}\]\s+)", raw)
        extracted: list[tuple[str, str, str]] = []
        for blk in blocks:
            s = blk.strip()
            if not re.match(r"^\[\d{1,2}\]\s+", s):
                continue
            lines = s.splitlines()
            title = re.sub(r"^\[\d{1,2}\]\s+", "", lines[0]).strip()
            url = ""
            body_lines: list[str] = []
            for ln in lines[1:]:
                st = ln.strip()
                if not url and st.startswith("Source: http"):
                    url = st.split(" | ", 1)[0].removeprefix("Source:").strip()
                    continue
                if st.startswith(("Site access notes", "- http")):
                    break
                body_lines.append(ln)
            body = "\n".join(body_lines).strip()
            if url:
                extracted.append((url, title, body))
        return extracted

    @staticmethod
    def _build_research_dossier(
        *,
        user_question: str,
        research_notes: list[str],
        tool_observations: list[tuple[str, dict[str, Any], bool, str]],
        collected_citations: list[CitationPart] | None = None,
        source_registry: SourceRegistry | None = None,
        stage1_result: Stage1ResearchResult | None = None,
        winning_source_ids: list[str] | None = None,
        pass1_findings: str = "",
        pass2_audit_summary: str = "",
        todo_summary: str = "",
        max_chars: int = 4000,
        for_stage1: bool = False,
    ) -> str:
        """Compile verified findings + canonical-ID `<evidence>` placed at the end of the prompt.

        Key guarantees:
        - Every source is keyed by its exact canonical `[N]` ID from `SourceRegistry` (zero
          citation drift or re-numbering across stages; raw tracking URLs stay out of the prompt).
        - When `winning_source_ids` / `stage1_result.source_ids` are provided, ONLY the winning
          raw snippets (looked up via `SourceRegistry`) + `finding`/`correction` are passed to the
          final answer model.
        - `<evidence>...</evidence>` is placed at the VERY END right before generation, with
          explicit grounding and recency-precedence instructions.
        """
        sections: list[str] = [f"User Request:\n{user_question}"]

        if research_notes and not for_stage1:
            notes_budget = min(
                520 if (pass1_findings or pass2_audit_summary) else 650, max_chars // 5
            )
            combined_notes = "\n---\n".join(note.strip() for note in research_notes if note.strip())
            if len(combined_notes) > notes_budget:
                head_len = int(notes_budget * 0.65)
                tail_len = max(80, notes_budget - head_len - 5)
                combined_notes = (
                    combined_notes[:head_len].rstrip()
                    + "\n...\n"
                    + combined_notes[-tail_len:].lstrip()
                )
            sections.append(f"Stage 1 Research Plan & Research Thinking Notes:\n{combined_notes}")

        if stage1_result is not None and not for_stage1:
            s1_lines: list[str] = []
            if stage1_result.finding:
                s1_lines.append(f"Finding: {stage1_result.finding}")
            if stage1_result.correction:
                s1_lines.append(f"Correction (overrides prior turn): {stage1_result.correction}")
            if stage1_result.source_ids:
                s1_lines.append(
                    "Winning Source IDs: "
                    + ", ".join(f"[{sid}]" for sid in stage1_result.source_ids)
                )
            if s1_lines:
                s1_text = "\n".join(s1_lines)
                s1_cap = min(680, max_chars // 4)
                if len(s1_text) > s1_cap:
                    s1_text = s1_text[: s1_cap - 1].rstrip() + "…"
                sections.append(f"Pass 1 Initial Findings (Verified Research Brief):\n{s1_text}")
        elif pass1_findings.strip() and not for_stage1:
            p1_clean = pass1_findings.strip()
            p1_cap = min(620, max_chars // 5)
            if len(p1_clean) > p1_cap:
                p1_clean = p1_clean[: p1_cap - 1].rstrip() + "…"
            sections.append(f"Pass 1 Initial Findings (Draft Brief):\n{p1_clean}")

        if pass2_audit_summary.strip() and not for_stage1:
            p2_clean = pass2_audit_summary.strip()
            p2_cap = min(650, max_chars // 4)
            if len(p2_clean) > p2_cap:
                p2_clean = p2_clean[: p2_cap - 1].rstrip() + "…"
            sections.append(
                "Pass 2 Independent Fact-Check & Corrections "
                "(MUST apply every correction and cover every newly researched angle below):\n"
                f"{p2_clean}"
            )

        if todo_summary.strip() and not for_stage1:
            td_clean = todo_summary.strip()
            if len(td_clean) > 420:
                td_clean = td_clean[:419].rstrip() + "…"
            sections.append(
                f"Research & Task Todo Checklist (cover all completed items cleanly):\n{td_clean}"
            )

        # Build or reuse the canonical SourceRegistry (never re-number existing IDs!)
        active_registry = source_registry if source_registry is not None else SourceRegistry()
        if source_registry is None:
            for cit in collected_citations or []:
                if cit.source:
                    active_registry.register(
                        cit.source,
                        title=cit.title,
                        snippet=cit.snippet,
                    )

        non_web_obs: list[tuple[int, str, dict[str, Any], bool, str]] = []
        web_queries_run: list[str] = []

        for idx, (tool_name, args, ok, content) in enumerate(tool_observations, 1):
            if tool_name == "web_search" and ok:
                q = str(args.get("query") or "").strip()
                if q:
                    web_queries_run.append(q)
                parsed_blocks = RunManager._extract_web_blocks_by_url(content)
                if parsed_blocks:
                    for url, title, body in parsed_blocks:
                        active_registry.register(
                            url,
                            title=title,
                            snippet=body[:240],
                            passage=body,
                        )
                    continue
                if source_registry is not None and len(source_registry) > 0:
                    # Passages are already registered directly inside SourceRegistry by web_search!
                    continue
            non_web_obs.append((idx, tool_name, args, ok, content))

        if not for_stage1:
            sections.append(
                "Final Answer Grounding Rules (internal — NEVER echo these instructions):\n"
                "1. ONLY state and cite facts explicitly present in `<evidence>` below using "
                "their EXACT canonical `[N]` IDs.\n"
                "2. Do NOT guess missing table cells or use `~` estimates — if a detail is not "
                "in `<evidence>`, state that it is not reported in the sources.\n"
                "3. RECENCY PRECEDENCE: If `<evidence>` contradicts earlier chat history, "
                "`<evidence>` ALWAYS wins — explicitly correct the earlier turn.\n"
                "4. Write ONE clean, direct, cohesive Markdown response — NO 'Step 1:', "
                "'Final Answer', or 'LLM Council Consensus' scaffolding."
            )

        obs_budget = max(900, max_chars - sum(len(s) for s in sections) - 160)
        evidence_parts: list[str] = []

        # 1. Pack non-web tool outputs (deep_research, fetch_url, consult_council, media_curate)
        has_deep_research_obs = any(tn == "deep_research" and ok for _, tn, _, ok, _ in non_web_obs)
        deep_research_text_blob = "\n".join(
            content for _, tn, _, ok, content in non_web_obs if tn == "deep_research" and ok
        )
        if non_web_obs:
            if has_deep_research_obs:
                non_web_budget = int(obs_budget * 0.90) if len(active_registry) > 0 else obs_budget
            else:
                non_web_budget = int(obs_budget * 0.45) if len(active_registry) > 0 else obs_budget
            obs_blocks: list[str] = []
            ok_non_web = sum(1 for _, _, _, ok, _ in non_web_obs if ok)
            divisor = max(min(ok_non_web or len(non_web_obs), 3), 1)
            per_obs_cap = max(450, non_web_budget // divisor)
            used_nw = 0
            for idx, tool_name, args, ok, content in non_web_obs:
                status = "OK" if ok else "ERROR"
                short_arg = str(
                    args.get("topic")
                    or args.get("query")
                    or args.get("path")
                    or (
                        strip_url_query_params(str(args.get("url") or ""))
                        if args.get("url")
                        else ""
                    )
                )
                if len(short_arg) > 90:
                    short_arg = short_arg[:87] + "..."
                rem = max(300, min(per_obs_cap, non_web_budget - used_nw))
                snippet = RunManager._compact_evidence_for_model(content, rem)
                header = (
                    f"### Tool {idx} ({tool_name}: {short_arg}) [{status}]"
                    if short_arg
                    else f"### Tool {idx} ({tool_name}) [{status}]"
                )
                block = f"{header}\n{snippet}"
                if used_nw + len(block) > non_web_budget and obs_blocks:
                    break
                obs_blocks.append(block)
                used_nw += len(block)
            if obs_blocks:
                evidence_parts.append("Tool Findings:\n" + "\n\n".join(obs_blocks))
                obs_budget = max(500, obs_budget - used_nw)

        # 2. Pack canonical-ID snippets from SourceRegistry (winning source_ids ONLY when provided!)
        if len(active_registry) > 0:
            if winning_source_ids and not for_stage1:
                selected_records = active_registry.lookup_many(winning_source_ids)
                if not selected_records:
                    selected_records = active_registry.all_records()
            else:
                all_recs = active_registry.all_records()
                if has_deep_research_obs and deep_research_text_blob:
                    # Avoid duplicating sources already summarized in the deep_research dossier
                    all_recs = [
                        rec for rec in all_recs if f"[{rec.id}]" not in deep_research_text_blob
                    ]
                max_sources = min(len(all_recs), 18 if pass2_audit_summary.strip() else 14)
                if len(all_recs) <= max_sources:
                    selected_records = all_recs
                elif pass2_audit_summary.strip():
                    tail_keep = min(5, max_sources // 3)
                    head_keep = max_sources - tail_keep
                    selected_records = all_recs[:head_keep] + all_recs[-tail_keep:]
                else:
                    selected_records = all_recs[:max_sources]

            if selected_records:
                overhead = 4 * len(selected_records)
                base_cap = max(140, (obs_budget - overhead) // max(len(selected_records), 1))

                raw_entries: list[tuple[str, str, str]] = []
                for rec in selected_records:
                    clean_body = " ".join(rec.best_evidence_text().split())
                    head = f"[{rec.id}] {rec.title} ({rec.domain}): "
                    raw_entries.append((rec.id, head, clean_body))

                short_total = sum(
                    len(h) + len(b) for _, h, b in raw_entries if len(h) + len(b) <= base_cap
                )
                long_count = sum(1 for _, h, b in raw_entries if len(h) + len(b) > base_cap)
                fair_cap = (
                    max(140, (obs_budget - overhead - short_total) // long_count)
                    if long_count
                    else base_cap
                )

                source_lines: list[str] = []
                for _sid, head, clean_body in raw_entries:
                    avail = max(80, fair_cap - len(head))
                    if len(clean_body) <= avail:
                        source_lines.append(f"{head}{clean_body}")
                    else:
                        cut = clean_body[: avail - 1].rstrip()
                        sp = cut.rfind(" ")
                        if sp > avail // 2:
                            cut = cut[:sp].rstrip()
                        source_lines.append(f"{head}{cut}…")

                q_note = (
                    f" (from {len(web_queries_run)} searches: {'; '.join(web_queries_run[:6])})"
                    if web_queries_run
                    else ""
                )
                evidence_parts.append(
                    f"Gathered Tool Evidence — Unified Grounded Web Sources{q_note} "
                    "(cite using these EXACT [N] numbers):\n" + "\n".join(source_lines)
                )

        # Place `<evidence>` block at the VERY END right before generation!
        if evidence_parts:
            sections.append("<evidence>\n" + "\n\n".join(evidence_parts) + "\n</evidence>")
        else:
            sections.append("<evidence>\n(No external evidence retrieved.)\n</evidence>")

        return "\n\n".join(sections)

    @staticmethod
    def _build_synthesis_messages(
        *,
        history: list[Message],
        user_message_id: str,
        synth_system: str,
        dossier: str,
        include_prior_turns: bool = True,
    ) -> list[dict[str, Any]]:
        """Build a lean conversation context for Loop 2 without intermediate tool clutter."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": synth_system}]
        if include_prior_turns:
            prior_turns: list[dict[str, Any]] = []
            for msg in history:
                if msg.id == user_message_id:
                    break
                if msg.role in ("user", "assistant"):
                    text = msg.plain_text().strip()
                    if text:
                        prior_turns.append({"role": msg.role, "content": text[:360]})
            messages.extend(prior_turns[-2:])
        messages.append({"role": "user", "content": dossier})
        return messages

    @staticmethod
    def _build_deterministic_rescue_answer(
        *,
        user_question: str,
        tool_observations: list[tuple[str, dict[str, Any], bool, str]],
        reason: str,
    ) -> str:
        """Guarantee a complete, readable answer directly from gathered research if LLM stalls."""
        lines = [
            f"Here are the verified research findings gathered for: **{user_question}**",
            f"*(Note: The local model did not finish drafting in time — {reason}. "
            "Showing the grounded research directly so nothing is lost.)*",
            "",
        ]
        successful = [(n, a, c) for (n, a, ok, c) in tool_observations if ok and c.strip()]
        if successful:
            for idx, (tool_name, _args, content) in enumerate(successful[:3], 1):
                lines.append(f"### Research Result {idx} (`{tool_name}`)")
                lines.append(RunManager._compact_evidence_for_model(content, 4500))
                lines.append("")
        elif tool_observations:
            lines.append("The attempted lookups returned errors:")
            for tool_name, args, _ok, content in tool_observations[:3]:
                lines.append(f"- `{tool_name}({json.dumps(args)})`: {content[:300]}")
        else:
            lines.append("No tool evidence was collected before the timeout. Please retry.")
        return "\n".join(lines).strip()

    async def _run_tool_call(
        self,
        *,
        active: ActiveRun,
        call: ParsedToolCall,
        history: list[Message],
        emit: Any,
        source_registry: SourceRegistry | None = None,
    ) -> tuple[ToolResult, str, str]:
        """Execute a tool call with approval gating, timeout, and output size capping."""
        tool = self._registry.get(call.name)
        if tool is None or not tool.enabled:
            valid_names = [t.name for t in self._registry.list_tools() if t.enabled]
            hint = ", ".join(valid_names) if valid_names else "(no tools enabled)"
            return (
                ToolResult(
                    ok=False,
                    content=f"Unknown or disabled tool '{call.name}'. Valid tools: {hint}",
                    error="unknown_tool",
                ),
                "unknown",
                "n/a",
            )

        approved_by = "auto"
        if tool.requires_approval:
            approved, approved_by = await self._approvals.ask(
                run_id=active.run_id,
                tool_name=tool.name,
                arguments=call.arguments,
                emit=emit,
            )
            if not approved:
                return (
                    ToolResult(
                        ok=False,
                        content=f"Tool call '{tool.name}' was denied by the user.",
                        error="denied",
                    ),
                    tool.source.value,
                    approved_by,
                )

        async def _ask_user(kind: str, payload: dict[str, Any]) -> Any:
            ok, _ = await self._approvals.ask(
                run_id=active.run_id,
                tool_name=tool.name,
                arguments={"kind": kind, **payload},
                emit=emit,
            )
            return ok

        ctx = ToolContext(
            emit=emit,
            ask=_ask_user,
            user={"id": "local", "name": "local", "valves": {}},
            conversation_id=active.conversation_id,
            history=list(history),
            valves={
                "_call_id": call.id,
                "_incognito": active.incognito,
                "_model": active.model,
                "_num_ctx": active.num_ctx,
                "_think": active.think_override,
            },
            source_registry=source_registry,
        )

        effective_timeout = (
            max(
                self._settings.tool_timeout_seconds,
                self._settings.council_total_timeout_seconds,
            )
            if tool.name == "consult_council"
            else self._settings.tool_timeout_seconds
        )
        try:
            result = await asyncio.wait_for(
                tool.run(call.arguments, ctx),
                timeout=effective_timeout,
            )
        except TimeoutError:
            return (
                ToolResult(
                    ok=False,
                    content=f"Tool '{tool.name}' timed out after {effective_timeout:.1f}s.",
                    error="timeout",
                ),
                tool.source.value,
                approved_by,
            )
        except Exception as exc:
            return (
                ToolResult(
                    ok=False,
                    content=f"Tool '{tool.name}' failed: {type(exc).__name__}: {exc}",
                    error="tool_exception",
                ),
                tool.source.value,
                approved_by,
            )

        max_chars = self._settings.tool_result_max_chars
        # Preserve full fetched webpages without truncating fetch_url tool outputs
        if tool.name != "fetch_url" and len(result.content) > max_chars:
            truncated_text = (
                result.content[:max_chars]
                + f"\n... [truncated {len(result.content) - max_chars} chars]"
            )
            return (
                ToolResult(
                    ok=result.ok,
                    content=truncated_text,
                    error=result.error,
                    truncated=True,
                ),
                tool.source.value,
                approved_by,
            )
        return result, tool.source.value, approved_by
