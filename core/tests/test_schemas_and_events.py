"""Tests for typed-parts message schemas and SSE run events."""

from __future__ import annotations

import json

import pytest
from pydantic import TypeAdapter, ValidationError

from core.agent.events import RunEvent
from core.schemas import (
    CitationPart,
    ErrorPart,
    FilePart,
    Message,
    MessagePart,
    SendMessageRequest,
    StatusPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    UsageInfo,
)


def test_all_typed_message_parts_roundtrip() -> None:
    parts: list[MessagePart] = [
        ThinkingPart(text="Let me check the clock."),
        ToolCallPart(
            id="c1",
            name="current_time",
            arguments={"timezone": "Africa/Johannesburg"},
            status="done",
        ),
        ToolResultPart(call_id="c1", ok=True, content="2026-12-05T14:02:11+02:00"),
        StatusPart(description="Checking clock", done=True),
        CitationPart(title="Time API", source="local", snippet="SAST UTC+2"),
        FilePart(name="notes.md", mime="text/markdown", ref="data/uploads/1"),
        ErrorPart(code="none", message="example"),
        TextPart(text="It is 14:02 in Johannesburg."),
    ]
    msg = Message(
        id="m_01",
        conversation_id="conv_01",
        parent_id=None,
        role="assistant",
        parts=parts,
        model="suns3t:latest",
        usage=UsageInfo(tokens_per_sec=6.2),
        created_at=1700000000000,
    )

    raw = msg.model_dump_json()
    restored = Message.model_validate_json(raw)
    assert restored == msg
    assert len(restored.parts) == 8
    assert isinstance(restored.parts[0], ThinkingPart)
    assert isinstance(restored.parts[1], ToolCallPart)
    assert isinstance(restored.parts[2], ToolResultPart)
    assert isinstance(restored.parts[7], TextPart)


def test_discriminated_union_rejects_unknown_part_type() -> None:
    adapter = TypeAdapter(list[MessagePart])
    with pytest.raises(ValidationError):
        adapter.validate_python([{"type": "unknown_part", "text": "nope"}])


def test_send_message_request_validation() -> None:
    with pytest.raises(ValidationError):
        SendMessageRequest()
    with pytest.raises(ValidationError):
        SendMessageRequest(text="   ")
    with pytest.raises(ValidationError):
        SendMessageRequest(text="hi", unexpected_field=123)  # type: ignore[call-arg]

    req = SendMessageRequest(text="Hello")
    parts = req.resolved_parts()
    assert parts == [TextPart(text="Hello")]


def test_all_run_event_types_serialize_to_sse() -> None:
    events = [
        RunEvent.run_start(
            run_id="r1", conversation_id="c1", model="suns3t:latest", preset="default"
        ),
        RunEvent.thinking_delta("hmm"),
        RunEvent.message_delta("hi"),
        RunEvent.tool_call(id="tc1", name="current_time", arguments={"timezone": "UTC"}),
        RunEvent.tool_status(id="tc1", description="Working", done=False),
        RunEvent.tool_result(id="tc1", ok=True, content="12:00"),
        RunEvent.citation(title="Doc", source="local", snippet="..."),
        RunEvent.approval_request(id="ap1", tool="run_script", arguments={"path": "a.sh"}),
        RunEvent.usage(UsageInfo(completion_tokens=10, tokens_per_sec=8.5)),
        RunEvent.message_done(message_id="m1"),
        RunEvent.error(code="ollama_error", message="boom"),
        RunEvent.run_end(run_id="r1", status="done"),
    ]
    assert len(events) == 12

    for ev in events:
        frame = ev.to_sse()
        assert frame.startswith(f"event: {ev.event}\ndata: ")
        assert frame.endswith("\n\n")
        data_line = frame.splitlines()[1].removeprefix("data: ")
        assert json.loads(data_line) == ev.data
