"""Per-run Task Queue Manager for staged, observable, non-hanging agent execution.

Breaks every agent run into explicit queued tasks:
  - research_step   (Loop 1: tool planning / direct answer)
  - tool_execution  (Running individual tool calls with timeout & audit)
  - context_compact (Trimming older tool outputs so prompt stays inside num_ctx)
  - draft_answer    (Loop 2: tools=None final formatted synthesis)
  - rescue_fallback (Deterministic grounded fallback if the LLM stalls or returns empty)

Each task transitions cleanly through queued -> running -> done | failed | timed_out | cancelled,
emitting live `tool.status` events and staying inspectable via GET /api/runs/{id}/tasks.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from core.agent.events import RunEvent

TaskKind = Literal[
    "orchestrate",
    "research_step",
    "tool_execution",
    "context_compact",
    "draft_answer",
    "compact_retry",
    "rescue_fallback",
]
TaskStatus = Literal["queued", "running", "done", "failed", "timed_out", "cancelled"]


@dataclass
class AgentTask:
    id: str
    kind: TaskKind
    title: str
    status: TaskStatus = "queued"
    detail: str = ""
    created_at: int = 0
    started_at: int | None = None
    ended_at: int | None = None

    @property
    def duration_ms(self) -> int | None:
        if self.started_at is None or self.ended_at is None:
            return None
        return max(0, self.ended_at - self.started_at)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
        }


class RunTaskQueue:
    """Ordered task queue for a single agent run with live SSE progress emission."""

    def __init__(
        self,
        run_id: str,
        emit: Callable[[RunEvent], Awaitable[None]],
    ) -> None:
        self.run_id = run_id
        self._emit = emit
        self._tasks: list[AgentTask] = []
        self._by_id: dict[str, AgentTask] = {}

    @property
    def tasks(self) -> list[AgentTask]:
        return list(self._tasks)

    def snapshot(self) -> list[dict[str, object]]:
        return [t.to_dict() for t in self._tasks]

    def enqueue(self, *, kind: TaskKind, title: str, detail: str = "") -> AgentTask:
        now = int(time.time() * 1000)
        task = AgentTask(
            id=f"tsk_{uuid.uuid4().hex[:10]}",
            kind=kind,
            title=title,
            status="queued",
            detail=detail,
            created_at=now,
        )
        self._tasks.append(task)
        self._by_id[task.id] = task
        return task

    async def start(self, task: AgentTask, *, detail: str | None = None) -> None:
        task.status = "running"
        task.started_at = int(time.time() * 1000)
        if detail is not None:
            task.detail = detail
        await self._emit_status(task, done=False)

    async def heartbeat(self, task: AgentTask, detail: str) -> None:
        """Emit an in-place progress update while a slow CPU task is still working."""
        if task.status != "running":
            return
        task.detail = detail
        await self._emit_status(task, done=False)

    async def finish(
        self,
        task: AgentTask,
        *,
        status: Literal["done", "failed", "timed_out", "cancelled"] = "done",
        detail: str | None = None,
    ) -> None:
        task.status = status
        task.ended_at = int(time.time() * 1000)
        if detail is not None:
            task.detail = detail
        await self._emit_status(task, done=True)

    async def _emit_status(self, task: AgentTask, *, done: bool) -> None:
        idx = self._tasks.index(task) + 1
        total = len(self._tasks)
        label = f"[{idx}/{total}] {task.title}"
        if task.detail:
            label = f"{label} — {task.detail}"
        await self._emit(
            RunEvent.tool_status(
                id=f"queue:{task.id}",
                description=label,
                done=done,
            )
        )


async def run_heartbeat_loop(
    queue: RunTaskQueue,
    task: AgentTask,
    *,
    stop_event: asyncio.Event,
    interval_seconds: float = 4.0,
    label: str = "Processing prompt on CPU",
) -> None:
    """Periodically emit elapsed-time heartbeats until first token or task completion."""
    started = time.monotonic()
    try:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
                break
            except TimeoutError:
                elapsed = int(time.monotonic() - started)
                await queue.heartbeat(task, f"{label} ({elapsed}s)…")
    except asyncio.CancelledError:
        return
