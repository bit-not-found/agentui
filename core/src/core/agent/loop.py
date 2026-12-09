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
from core.agent.events import RunEvent
from core.agent.history import prepare_conversation_history
from core.agent.prompts import build_synthesis_system_prompt, build_system_prompt
from core.agent.router import route_user_turn
from core.agent.task_queue import AgentTask, RunTaskQueue, run_heartbeat_loop
from core.config import Settings
from core.llm.adapter import (
    ParsedToolCall,
    build_chat_payload,
    messages_to_ollama,
    parse_chat_chunk,
)
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient, OllamaError
from core.memory.store import (
    MemoryStore,
    format_memory_context,
    is_memory_overview_query,
)
from core.schemas import (
    CitationPart,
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
from core.store.repo import Repository
from core.tools.base import ToolContext, ToolResult
from core.tools.registry import ToolRegistry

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


@dataclass
class ActiveRun:
    """In-flight background run state with multi-subscriber SSE replay and clean cancellation."""

    run_id: str
    conversation_id: str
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
    ) -> None:
        self._settings = settings
        self._repo = repo
        self._ollama = ollama
        self._model_manager = model_manager
        self._registry = registry
        self._approvals = approvals
        self._memory_store = memory_store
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

    def list_active_runs(self) -> list[ActiveRun]:
        return [r for r in self._active_runs.values() if not r.finished]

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
    ) -> tuple[str, AsyncIterator[RunEvent]]:
        """Spawn a detached background run task and return `(run_id, event_stream)`."""
        run_id = f"run_{uuid.uuid4().hex[:16]}"
        active = ActiveRun(run_id=run_id, conversation_id=conversation_id)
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
        received_any = False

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
                    await emit(RunEvent.thinking_delta(parsed.thinking_delta))

                if parsed.text_delta:
                    text_sink.append(parsed.text_delta)
                    await emit(RunEvent.message_delta(parsed.text_delta))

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

                if parsed.done and parsed.usage is not None:
                    final_usage = parsed.usage
                    await emit(RunEvent.usage(final_usage))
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

        collected_citations: list[CitationPart] = []

        async def emit(event: RunEvent) -> None:
            if event.event == "citation":
                collected_citations.append(
                    CitationPart(
                        title=str(event.data.get("title") or ""),
                        source=str(event.data.get("source") or ""),
                        snippet=str(event.data.get("snippet") or ""),
                    )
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

            caps = await self._model_manager.get_capabilities(model)
            full_history = await self._repo.load_thread(conversation_id, user_message.id)
            user_plain_text = user_message.plain_text()

            # Rolling conversation history compaction (keeps recent turns verbatim,
            # summarizes older turns in SQLite so long chats never overflow num_ctx)
            prepared_history = await prepare_conversation_history(
                conversation_id=conversation_id,
                history=full_history,
                memory_store=self._memory_store if self._settings.memory_enabled else None,
                window_messages=self._settings.history_window_messages,
                max_chars=self._settings.history_max_chars,
            )
            history = list(prepared_history.recent_messages)
            rolling_history_summary = prepared_history.rolling_summary

            # Query-dependent Latent Semantic Memory recall (Memorilla fixed-budget read path)
            memory_context = ""
            if self._memory_store is not None and self._settings.memory_enabled:
                is_overview = is_memory_overview_query(user_plain_text)
                mem_budget = (
                    min(self._settings.memory_recall_max_chars, 900 if is_overview else 650)
                    if (caps.parameter_size_b is not None and caps.parameter_size_b >= 3.0)
                    else (1100 if is_overview else self._settings.memory_recall_max_chars)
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
                        recalled_hits = await self._memory_store.recall(
                            user_plain_text,
                            exclude_conversation_id=conversation_id,
                            top_k=self._settings.memory_recall_top_k,
                            max_chars=mem_budget,
                            min_score=0.22,
                        )
                        if recalled_hits:
                            recalled_block = format_memory_context(
                                recalled_hits, max_chars=mem_budget
                            )
                            if recalled_block:
                                mem_sections.append(recalled_block)
                            logger.info(
                                "Recalled latent memory run_id=%s hits=%d chars=%d",
                                run_id,
                                len(recalled_hits),
                                len(recalled_block),
                            )
                        has_fact_hit = any(h.kind == "fact" for h in recalled_hits)
                        if not has_fact_hit:
                            facts_brief = await self._memory_store.format_durable_facts_brief(
                                limit=3, max_chars=240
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
            route = route_user_turn(
                user_plain_text,
                all_enabled_tools,
                enable_proactive_grounding=self._settings.proactive_grounding,
            )
            logger.info(
                "Routed run_id=%s mode=%s reason=%s tools=%d",
                run_id,
                route.mode,
                route.reason,
                len(route.selected_tools),
            )

            # ------------------------------------------------------------------
            # LOOP 1: Direct Chat / Proactive Grounding / Staged Tool Loop
            # ------------------------------------------------------------------
            used_tools = False
            final_text_emitted = False
            final_assistant_text = ""
            final_assistant_msg_id: str | None = None
            final_citations: list[CitationPart] = []
            research_notes: list[str] = []
            tool_observations: list[tuple[str, dict[str, Any], bool, str]] = []
            seen_call_keys: set[str] = set()

            # Fast CPU path: for clear URL / live-web / recency queries, run the exact
            # retrieval tool(s) immediately (~2-4s) before calling the model, then hand
            # the compact grounded evidence directly to Loop 2 (ONE single LLM call!).
            if route.mode == "proactive_ground" and route.proactive_calls:
                used_tools = True
                proactive_parsed = [
                    ParsedToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name=pc.tool_name,
                        arguments=pc.arguments,
                    )
                    for pc in route.proactive_calls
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
                    )
                    dur_ms = int((time.monotonic() - t0) * 1000)
                    await task_queue.finish(
                        tool_task,
                        status="done" if res.ok else "failed",
                        detail=f"{dur_ms}ms ({len(res.content)} chars)",
                    )
                    return call, tool_task, res, src, appr, dur_ms

                if len(queued_proactive) > 1:
                    proactive_results = list(
                        await asyncio.gather(
                            *(_exec_proactive_item(c, t) for c, t in queued_proactive)
                        )
                    )
                else:
                    proactive_results = [
                        await _exec_proactive_item(c, t) for c, t in queued_proactive
                    ]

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
                    fb_call = ParsedToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name="web_search",
                        arguments={"query": route.fallback_search_query, "deep": True},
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
            else:
                enabled_tools = route.selected_tools if route.mode == "tool_loop" else []
                tool_schemas = (
                    self._registry.schemas(enabled_tools, compact=True) if enabled_tools else None
                )
                loop1_steps = preset.config.max_steps if enabled_tools else 1

            effective_user_question = route.effective_user_text or user_plain_text

            system_prompt = build_system_prompt(
                base_system_prompt,
                enabled_tools=enabled_tools,
                timezone_name=self._settings.timezone,
                history_summary=rolling_history_summary or None,
                memory_context=memory_context or None,
            )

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

                latest_tool_budget = (
                    min(self._settings.history_tool_result_max_chars, 1600)
                    if (caps.parameter_size_b is not None and caps.parameter_size_b >= 3.0)
                    else self._settings.history_tool_result_max_chars
                )
                compact_history = self._compact_history_for_loop(
                    history,
                    latest_tool_max_chars=latest_tool_budget,
                )
                ollama_messages = messages_to_ollama(
                    compact_history,
                    system_prompt=system_prompt,
                    include_thinking=include_thinking,
                )
                payload = build_chat_payload(
                    model=model,
                    messages=ollama_messages,
                    tools=tool_schemas,
                    options=merged_options,
                    default_num_ctx=self._settings.default_num_ctx,
                    default_keep_alive=self._settings.default_keep_alive,
                    think=effective_think,
                    caps=caps,
                    stream=True,
                )

                try:
                    step_res = await self._stream_llm_step(
                        active=active,
                        payload=payload,
                        emit=emit,
                        task_queue=task_queue,
                        current_task=step_task,
                        heartbeat_label="Model reading context on CPU",
                        text_sink=text_chunks,
                        thinking_sink=thinking_chunks,
                    )
                except _StepStallTimeout as stall:
                    await task_queue.finish(step_task, status="timed_out", detail=str(stall))
                    logger.warning(
                        "Loop 1 step timed out run_id=%s step=%d phase=%s; moving to Loop 2",
                        run_id,
                        step_idx + 1,
                        stall.phase,
                    )
                    if thinking_chunks:
                        research_notes.append("".join(thinking_chunks).strip())
                    if used_tools or tool_observations:
                        # We already have research data: hand straight off to Loop 2!
                        text_chunks = []
                        thinking_chunks = []
                        break
                    raise OllamaError(str(stall), status_code=504, code="llm_timeout") from stall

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

                await task_queue.finish(
                    step_task,
                    status="done",
                    detail=(
                        f"Requested {len(collected_calls)} tool(s)"
                        if collected_calls
                        else "Drafted response"
                    ),
                )

                parts: list[MessagePart] = []
                thinking_text = step_res.thinking.strip()
                if thinking_text:
                    parts.append(ThinkingPart(text=step_res.thinking))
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

                if assistant_text or not parts:
                    parts.append(TextPart(text=assistant_text))

                has_real_final_answer = (not collected_calls) and bool(assistant_text.strip())
                if has_real_final_answer and collected_citations:
                    seen_sources: set[str] = set()
                    for cit in collected_citations:
                        if cit.source not in seen_sources:
                            seen_sources.add(cit.source)
                            parts.append(cit)
                            final_citations.append(cit)
                    collected_citations.clear()

                assistant_msg = await self._repo.add_message(
                    conversation_id=conversation_id,
                    parent_id=last_parent_id,
                    role="assistant",
                    parts=parts,
                    model=model,
                    usage=step_res.usage,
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

            # ------------------------------------------------------------------
            # LOOP 2: Fast Model Handoff (tools=None) + Compact Retry + Rescue
            # Immediately points the model at dense, boilerplate-stripped web
            # evidence within a CPU-safe token budget so prefill is fast and
            # answers always come from the model (not a 180s timeout fallback).
            # ------------------------------------------------------------------
            if not final_text_emitted and used_tools:
                if active.cancel_event.is_set():
                    raise asyncio.CancelledError()

                steps_completed += 1
                text_chunks = []
                thinking_chunks = []
                synth_usage: UsageInfo | None = None
                synth_text = ""
                synth_thinking = ""

                synth_system = build_synthesis_system_prompt(
                    base_system_prompt,
                    timezone_name=self._settings.timezone,
                    memory_context=memory_context or None,
                )
                effective_num_ctx = merged_options.num_ctx or self._settings.default_num_ctx
                # Model-size-aware CPU handoff budget:
                #   <=2.5B (e.g. 1.7B @ ~30 tok/s prefill): up to 2600 chars (~25s prefill)
                #   >=3.0B (e.g. 4.2B @ ~10 tok/s prefill): up to 1800 chars (~42-50s prefill)
                # Full gathered pages remain 100% untruncated in SQLite & tool.result.
                model_cap = (
                    1800
                    if (caps.parameter_size_b is not None and caps.parameter_size_b >= 3.0)
                    else self._settings.synthesis_max_dossier_chars
                )
                dossier_budget = min(
                    self._settings.synthesis_max_dossier_chars,
                    model_cap,
                    max(1200, int(effective_num_ctx * 2.2)),
                )
                dossier = self._build_research_dossier(
                    user_question=effective_user_question,
                    research_notes=research_notes,
                    tool_observations=tool_observations,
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

                synth_payload = build_chat_payload(
                    model=model,
                    messages=synth_messages,
                    tools=None,
                    options=merged_options,
                    default_num_ctx=self._settings.default_num_ctx,
                    default_keep_alive=self._settings.default_keep_alive,
                    think=synth_think,
                    caps=caps,
                    stream=True,
                )

                can_compact_retry = len(dossier) > 1800

                draft_failed_reason: str | None = None
                stalled_on_attempt1 = False
                try:
                    synth_res = await self._stream_llm_step(
                        active=active,
                        payload=synth_payload,
                        emit=emit,
                        task_queue=task_queue,
                        current_task=draft_task,
                        heartbeat_label="Drafting answer on CPU",
                        text_sink=text_chunks,
                        thinking_sink=thinking_chunks,
                    )
                    synth_text = synth_res.text
                    synth_thinking = synth_res.thinking
                    synth_usage = synth_res.usage
                    if synth_text.strip():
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
                        retry_res = await self._stream_llm_step(
                            active=active,
                            payload=retry_payload,
                            emit=emit,
                            task_queue=task_queue,
                            current_task=retry_task,
                            heartbeat_label="Drafting compact answer on CPU",
                            text_sink=text_chunks,
                            thinking_sink=thinking_chunks,
                        )
                        synth_text = retry_res.text
                        synth_thinking = retry_res.thinking
                        synth_usage = retry_res.usage
                        if synth_text.strip():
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

                await emit(
                    RunEvent.tool_status(
                        id="synthesis",
                        description="Final answer drafted from research.",
                        done=True,
                    )
                )

                synth_parts: list[MessagePart] = []
                if synth_thinking:
                    synth_parts.append(ThinkingPart(text=synth_thinking))
                synth_parts.append(TextPart(text=synth_text))

                if collected_citations:
                    seen_sources = set()
                    for cit in collected_citations:
                        if cit.source not in seen_sources:
                            seen_sources.add(cit.source)
                            synth_parts.append(cit)
                            final_citations.append(cit)
                    collected_citations.clear()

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
            if (
                self._memory_store is not None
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
                    logger.info(
                        "Persisted turn memory run_id=%s facts=%d episodes=%d",
                        run_id,
                        ingested["facts_saved"],
                        ingested["episodes_saved"],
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

        # Clean line-boundary trim for regular RAG passages
        cut = cleaned[:budget]
        nl = cut.rfind("\n")
        if nl > budget // 2:
            cut = cut[:nl]
        return cut.rstrip() + "\n...[trimmed for fast model prefill]"

    @staticmethod
    def _build_research_dossier(
        *,
        user_question: str,
        research_notes: list[str],
        tool_observations: list[tuple[str, dict[str, Any], bool, str]],
        max_chars: int = 3400,
    ) -> str:
        """Compile Loop 1 thinking notes and tool outputs into a fast, zero-fluff model handoff."""
        sections: list[str] = [f"User Request:\n{user_question}"]

        if research_notes:
            notes_budget = min(450, max_chars // 6)
            combined_notes = "\n---\n".join(note.strip() for note in research_notes if note.strip())
            if len(combined_notes) > notes_budget:
                combined_notes = "..." + combined_notes[-notes_budget:]
            sections.append(f"Research Thinking Notes (from Phase 1):\n{combined_notes}")

        if tool_observations:
            # Prefer successful tool outputs first, most recent first, within strict CPU budget
            ordered = sorted(
                enumerate(tool_observations, 1),
                key=lambda item: (item[1][2], item[0]),
                reverse=True,
            )
            obs_blocks: list[str] = []
            obs_budget = max(700, max_chars - sum(len(s) for s in sections) - 180)
            ok_count = sum(1 for _, (_, _, ok, _) in ordered if ok)
            divisor = max(min(ok_count or len(ordered), 2), 1)
            per_obs_cap = max(600, obs_budget // divisor)
            used = 0
            for idx, (tool_name, args, ok, content) in ordered:
                status = "OK" if ok else "ERROR"
                # Compact pointer label (avoid dumping long JSON argument dicts)
                short_arg = str(args.get("url") or args.get("query") or args.get("path") or "")
                if len(short_arg) > 90:
                    short_arg = short_arg[:87] + "..."
                remaining_budget = max(350, min(per_obs_cap, obs_budget - used))
                snippet = RunManager._compact_evidence_for_model(content, remaining_budget)
                header = (
                    f"### Source {idx} ({tool_name}: {short_arg}) [{status}]"
                    if short_arg
                    else f"### Source {idx} ({tool_name}) [{status}]"
                )
                block = f"{header}\n{snippet}"
                if used + len(block) > obs_budget and obs_blocks:
                    break
                obs_blocks.append(block)
                used += len(block)
            sections.append("Gathered Tool Evidence:\n" + "\n\n".join(obs_blocks))

        sections.append(
            "Answer the user's request directly using the gathered sources above, "
            "with [1], [2] citations."
        )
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
            valves={"_call_id": call.id},
        )

        try:
            result = await asyncio.wait_for(
                tool.run(call.arguments, ctx),
                timeout=self._settings.tool_timeout_seconds,
            )
        except TimeoutError:
            return (
                ToolResult(
                    ok=False,
                    content=(
                        f"Tool '{tool.name}' timed out after "
                        f"{self._settings.tool_timeout_seconds:.1f}s."
                    ),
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
