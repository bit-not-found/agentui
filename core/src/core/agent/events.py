"""Run stream event schema (PLAN.md section 11) and SSE framing."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.schemas import MediaItem, TodoItem, TodoListResponse, UsageInfo

EventType = Literal[
    "run.start",
    "message.delta",
    "thinking.delta",
    "agent.stage",
    "todo.updated",
    "tool.call",
    "tool.status",
    "tool.result",
    "citation",
    "media",
    "file",
    "approval.request",
    "usage",
    "message.done",
    "error",
    "run.end",
]


class RunStartData(BaseModel):
    run_id: str
    conversation_id: str
    model: str
    preset: str
    queued: bool = False


class MessageDeltaData(BaseModel):
    text: str


class ThinkingDeltaData(BaseModel):
    text: str


class AgentStageData(BaseModel):
    stage: str = "research"
    title: str = "Research Agent"
    text: str = ""
    done: bool = False


class ToolCallData(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolStatusData(BaseModel):
    id: str
    description: str
    done: bool = False


class ToolResultData(BaseModel):
    id: str
    ok: bool
    content: str


class CitationData(BaseModel):
    id: str | None = None
    title: str
    source: str
    snippet: str = ""


class MediaShelfData(BaseModel):
    shelf_title: str = "Media"
    layout: Literal["list", "shelf"] = "shelf"
    items: list[MediaItem] = Field(default_factory=list)


class FileEventData(BaseModel):
    file_id: str
    name: str
    mime: str
    ref: str
    download_url: str
    size_bytes: int = 0
    file_format: str = "other"
    summary: str = ""
    kind: Literal["upload", "export"] = "export"


class ApprovalRequestData(BaseModel):
    id: str
    kind: Literal["approval", "input"] = "approval"
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class MessageDoneData(BaseModel):
    message_id: str


class ErrorData(BaseModel):
    code: str
    message: str


class RunEndData(BaseModel):
    run_id: str
    status: Literal["done", "cancelled", "error"]


class RunEvent(BaseModel):
    """Canonical SSE event emitted during an agent run."""

    event: EventType
    data: dict[str, Any]

    def to_sse(self) -> str:
        """Encode as an SSE frame."""
        payload = json.dumps(self.data, separators=(",", ":"), ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n"

    @classmethod
    def run_start(
        cls,
        *,
        run_id: str,
        conversation_id: str,
        model: str,
        preset: str,
        queued: bool = False,
    ) -> RunEvent:
        return cls(
            event="run.start",
            data=RunStartData(
                run_id=run_id,
                conversation_id=conversation_id,
                model=model,
                preset=preset,
                queued=queued,
            ).model_dump(),
        )

    @classmethod
    def message_delta(cls, text: str) -> RunEvent:
        return cls(event="message.delta", data=MessageDeltaData(text=text).model_dump())

    @classmethod
    def thinking_delta(cls, text: str) -> RunEvent:
        return cls(event="thinking.delta", data=ThinkingDeltaData(text=text).model_dump())

    @classmethod
    def agent_stage(
        cls,
        *,
        text: str = "",
        stage: str = "research",
        title: str = "Research Agent",
        done: bool = False,
    ) -> RunEvent:
        return cls(
            event="agent.stage",
            data=AgentStageData(
                stage=stage,
                title=title,
                text=text,
                done=done,
            ).model_dump(),
        )

    @classmethod
    def todo_updated(
        cls,
        *,
        conversation_id: str,
        items: list[TodoItem],
    ) -> RunEvent:
        return cls(
            event="todo.updated",
            data=TodoListResponse.from_items(conversation_id, items).model_dump(),
        )

    @classmethod
    def tool_call(cls, *, id: str, name: str, arguments: dict[str, Any]) -> RunEvent:
        return cls(
            event="tool.call",
            data=ToolCallData(id=id, name=name, arguments=arguments).model_dump(),
        )

    @classmethod
    def tool_status(cls, *, id: str, description: str, done: bool = False) -> RunEvent:
        return cls(
            event="tool.status",
            data=ToolStatusData(id=id, description=description, done=done).model_dump(),
        )

    @classmethod
    def tool_result(cls, *, id: str, ok: bool, content: str) -> RunEvent:
        return cls(
            event="tool.result",
            data=ToolResultData(id=id, ok=ok, content=content).model_dump(),
        )

    @classmethod
    def citation(
        cls, *, title: str, source: str, snippet: str = "", id: str | None = None
    ) -> RunEvent:
        return cls(
            event="citation",
            data=CitationData(id=id, title=title, source=source, snippet=snippet).model_dump(
                exclude_none=True
            ),
        )

    @classmethod
    def media(
        cls,
        *,
        shelf_title: str,
        items: list[MediaItem],
        layout: Literal["list", "shelf"] = "shelf",
    ) -> RunEvent:
        return cls(
            event="media",
            data=MediaShelfData(shelf_title=shelf_title, layout=layout, items=items).model_dump(
                exclude_none=True
            ),
        )

    @classmethod
    def file(
        cls,
        *,
        file_id: str,
        name: str,
        mime: str,
        ref: str,
        download_url: str,
        size_bytes: int = 0,
        file_format: str = "other",
        summary: str = "",
        kind: Literal["upload", "export"] = "export",
    ) -> RunEvent:
        return cls(
            event="file",
            data=FileEventData(
                file_id=file_id,
                name=name,
                mime=mime,
                ref=ref,
                download_url=download_url,
                size_bytes=size_bytes,
                file_format=file_format,
                summary=summary,
                kind=kind,
            ).model_dump(),
        )

    @classmethod
    def approval_request(
        cls,
        *,
        id: str,
        tool: str,
        arguments: dict[str, Any],
        kind: Literal["approval", "input"] = "approval",
    ) -> RunEvent:
        return cls(
            event="approval.request",
            data=ApprovalRequestData(id=id, kind=kind, tool=tool, arguments=arguments).model_dump(),
        )

    @classmethod
    def usage(cls, usage: UsageInfo) -> RunEvent:
        return cls(event="usage", data=usage.model_dump(exclude_none=True))

    @classmethod
    def message_done(cls, *, message_id: str) -> RunEvent:
        return cls(event="message.done", data=MessageDoneData(message_id=message_id).model_dump())

    @classmethod
    def error(cls, *, code: str, message: str) -> RunEvent:
        return cls(event="error", data=ErrorData(code=code, message=message).model_dump())

    @classmethod
    def run_end(
        cls,
        *,
        run_id: str,
        status: Literal["done", "cancelled", "error"],
    ) -> RunEvent:
        return cls(event="run.end", data=RunEndData(run_id=run_id, status=status).model_dump())


def format_sse_frame(event: str, data: dict[str, Any]) -> str:
    """Generic SSE frame helper (used by non-run streams like model pulls)."""
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"
