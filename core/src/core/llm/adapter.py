"""Ollama-version-specific adapter module (PLAN.md section 19 & docs/ollama-notes.md).

All version-sensitive behavior — capabilities detection, `think` parameter
gating, context length extraction, typed-parts <-> Ollama message translation,
tool call parsing, and usage/tokens-per-second calculation — lives here.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from core.schemas import (
    Message,
    RunOptions,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    UsageInfo,
)

_OLLAMA_OPTION_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "num_ctx",
    "num_predict",
    "num_thread",
    "repeat_penalty",
    "seed",
    "stop",
)


@dataclass(frozen=True)
class ModelCapabilities:
    """Normalized model capabilities across Ollama versions."""

    capabilities: list[str] = field(default_factory=list)
    supports_thinking: bool = False
    thinking_values: list[bool] = field(default_factory=list)
    thinking_default: bool = False
    supports_tools: bool = False
    context_length: int | None = None
    parameter_size_b: float | None = None


@dataclass(frozen=True)
class ParsedToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ParsedChatChunk:
    text_delta: str = ""
    thinking_delta: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    done: bool = False
    done_reason: str | None = None
    usage: UsageInfo | None = None
    error: str | None = None


def extract_context_length(
    show_payload: dict[str, Any] | None = None,
    tags_entry: dict[str, Any] | None = None,
) -> int | None:
    """Extract the model's maximum context length across Ollama payload shapes.

    Ollama 0.40+ includes `details.context_length` in `/api/tags`, while
    `/api/show` stores `<architecture>.context_length` under `model_info`.
    """
    if tags_entry:
        details = tags_entry.get("details")
        if isinstance(details, dict):
            ctx = details.get("context_length")
            if isinstance(ctx, int) and ctx > 0:
                return ctx

    if show_payload:
        details = show_payload.get("details")
        if isinstance(details, dict):
            ctx = details.get("context_length")
            if isinstance(ctx, int) and ctx > 0:
                return ctx

        model_info = show_payload.get("model_info")
        if isinstance(model_info, dict):
            for key, value in model_info.items():
                if key.endswith(".context_length") and isinstance(value, int) and value > 0:
                    return value

    return None


_PARAM_SIZE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([bm])", re.IGNORECASE)


def extract_parameter_size_b(
    show_payload: dict[str, Any] | None = None,
    tags_entry: dict[str, Any] | None = None,
) -> float | None:
    """Extract approximate model parameter count in billions (e.g. 1.72, 4.21)."""
    if show_payload and isinstance(show_payload.get("model_info"), dict):
        count = show_payload["model_info"].get("general.parameter_count")
        if isinstance(count, (int, float)) and count > 0:
            return round(float(count) / 1e9, 2)

    for source in (show_payload, tags_entry):
        if not source:
            continue
        details = source.get("details")
        if isinstance(details, dict):
            raw_size = details.get("parameter_size")
            if isinstance(raw_size, str):
                m = _PARAM_SIZE_RE.search(raw_size)
                if m:
                    val = float(m.group(1))
                    unit = m.group(2).lower()
                    return round(val / 1000.0 if unit == "m" else val, 2)
    return None


def parse_capabilities(
    show_payload: dict[str, Any] | None = None,
    tags_entry: dict[str, Any] | None = None,
) -> ModelCapabilities:
    """Extract normalized capabilities from `/api/show` and/or `/api/tags`."""
    raw_caps: list[str] = []
    if show_payload and isinstance(show_payload.get("capabilities"), list):
        raw_caps = [str(c) for c in show_payload["capabilities"]]
    elif tags_entry and isinstance(tags_entry.get("capabilities"), list):
        raw_caps = [str(c) for c in tags_entry["capabilities"]]

    thinking_values: list[bool] = []
    thinking_default = False
    if show_payload and isinstance(show_payload.get("thinking"), dict):
        thinking_obj = show_payload["thinking"]
        vals = thinking_obj.get("values")
        if isinstance(vals, list):
            thinking_values = [bool(v) for v in vals]
        thinking_default = bool(thinking_obj.get("default", False))

    supports_thinking = "thinking" in raw_caps or (True in thinking_values)
    supports_tools = "tools" in raw_caps
    context_length = extract_context_length(show_payload=show_payload, tags_entry=tags_entry)
    parameter_size_b = extract_parameter_size_b(show_payload=show_payload, tags_entry=tags_entry)

    return ModelCapabilities(
        capabilities=raw_caps,
        supports_thinking=supports_thinking,
        thinking_values=thinking_values,
        thinking_default=thinking_default,
        supports_tools=supports_tools,
        context_length=context_length,
        parameter_size_b=parameter_size_b,
    )


def resolve_think_param(requested: bool | None, caps: ModelCapabilities) -> bool | None:
    """Decide whether to include the top-level `think` field in `/api/chat`.

    Probed on Ollama 0.40.7: sending `"think": true` to a model without the
    `thinking` capability (e.g. `llama3.2:1b`) returns HTTP 400. Returning
    `None` instructs the payload builder to omit the key altogether.
    """
    if requested is None:
        return None
    if not caps.supports_thinking:
        return None
    return requested


def messages_to_ollama(
    messages: list[Message],
    *,
    system_prompt: str | None = None,
    include_thinking: bool = False,
) -> list[dict[str, Any]]:
    """Translate typed-parts messages into Ollama `/api/chat` message objects."""
    result: list[dict[str, Any]] = []
    if system_prompt:
        result.append({"role": "system", "content": system_prompt})

    # Map tool call IDs -> names so subsequent role="tool" messages can set tool_name.
    call_names: dict[str, str] = {}

    for msg in messages:
        if msg.role in ("system", "user"):
            content = "\n".join(p.text for p in msg.parts if isinstance(p, TextPart))
            result.append({"role": msg.role, "content": content})
            continue

        if msg.role == "assistant":
            text_chunks = [p.text for p in msg.parts if isinstance(p, TextPart)]
            thinking_chunks = [p.text for p in msg.parts if isinstance(p, ThinkingPart)]
            tool_calls: list[dict[str, Any]] = []
            for p in msg.parts:
                if isinstance(p, ToolCallPart):
                    call_names[p.id] = p.name
                    tool_calls.append(
                        {
                            "id": p.id,
                            "function": {
                                "name": p.name,
                                "arguments": p.arguments,
                            },
                        }
                    )

            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_chunks),
            }
            if include_thinking and thinking_chunks:
                entry["thinking"] = "".join(thinking_chunks)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            result.append(entry)
            continue

        if msg.role == "tool":
            for p in msg.parts:
                if isinstance(p, ToolResultPart):
                    tool_entry: dict[str, Any] = {
                        "role": "tool",
                        "content": p.content,
                    }
                    tool_name = call_names.get(p.call_id)
                    if tool_name:
                        tool_entry["tool_name"] = tool_name
                    result.append(tool_entry)

    return result


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    options: RunOptions | None = None,
    default_num_ctx: int = 4096,
    default_keep_alive: str | int = "10m",
    think: bool | None = None,
    caps: ModelCapabilities | None = None,
    stream: bool = True,
) -> dict[str, Any]:
    """Build a version-safe Ollama `/api/chat` JSON payload."""
    ollama_options: dict[str, Any] = {"num_ctx": default_num_ctx}
    keep_alive: str | int = default_keep_alive
    requested_think = think

    if options is not None:
        for field_name in _OLLAMA_OPTION_FIELDS:
            value = getattr(options, field_name)
            if value is not None:
                ollama_options[field_name] = value
        if options.keep_alive is not None:
            keep_alive = options.keep_alive
        if requested_think is None and options.think is not None:
            requested_think = options.think

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "keep_alive": keep_alive,
        "options": ollama_options,
    }

    if tools:
        payload["tools"] = tools

    effective_caps = caps if caps is not None else ModelCapabilities()
    resolved_think = resolve_think_param(requested_think, effective_caps)
    if resolved_think is not None:
        payload["think"] = resolved_think

    return payload


def build_unload_payload(model: str) -> dict[str, Any]:
    """Build the Ollama payload that immediately unloads a model from RAM."""
    return {"model": model, "messages": [], "keep_alive": 0}


def parse_usage(raw_chunk: dict[str, Any]) -> UsageInfo | None:
    """Compute token counts, latencies (ms), and tokens/sec from a final chunk."""
    eval_count = raw_chunk.get("eval_count")
    eval_duration = raw_chunk.get("eval_duration")
    prompt_eval_count = raw_chunk.get("prompt_eval_count")
    prompt_cached = raw_chunk.get("prompt_eval_cached_count")
    load_duration = raw_chunk.get("load_duration")
    prompt_eval_duration = raw_chunk.get("prompt_eval_duration")
    total_duration = raw_chunk.get("total_duration")

    has_any = any(
        v is not None
        for v in (
            eval_count,
            eval_duration,
            prompt_eval_count,
            load_duration,
            total_duration,
        )
    )
    if not has_any:
        return None

    tokens_per_sec: float | None = None
    if isinstance(eval_count, int) and isinstance(eval_duration, int) and eval_duration > 0:
        tokens_per_sec = round(eval_count / (eval_duration / 1e9), 2)

    total_tokens: int | None = None
    if isinstance(prompt_eval_count, int) or isinstance(eval_count, int):
        total_tokens = (prompt_eval_count or 0) + (eval_count or 0)

    def _ns_to_ms(value: Any) -> float | None:
        if isinstance(value, (int, float)) and value >= 0:
            return round(value / 1e6, 2)
        return None

    return UsageInfo(
        prompt_tokens=prompt_eval_count if isinstance(prompt_eval_count, int) else None,
        completion_tokens=eval_count if isinstance(eval_count, int) else None,
        total_tokens=total_tokens,
        prompt_cached_tokens=prompt_cached if isinstance(prompt_cached, int) else None,
        tokens_per_sec=tokens_per_sec,
        load_duration_ms=_ns_to_ms(load_duration),
        prompt_eval_duration_ms=_ns_to_ms(prompt_eval_duration),
        eval_duration_ms=_ns_to_ms(eval_duration),
        total_duration_ms=_ns_to_ms(total_duration),
    )


def parse_chat_chunk(raw_chunk: dict[str, Any]) -> ParsedChatChunk:
    """Parse one NDJSON object emitted by Ollama `/api/chat`."""
    if "error" in raw_chunk and raw_chunk["error"]:
        return ParsedChatChunk(done=True, error=str(raw_chunk["error"]))

    message = raw_chunk.get("message") or {}
    text_delta = message.get("content") or ""
    thinking_delta = message.get("thinking") or ""

    parsed_tool_calls: list[ParsedToolCall] = []
    raw_tool_calls = message.get("tool_calls") or []
    if isinstance(raw_tool_calls, list):
        for tc in raw_tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {"_raw": raw_args}
            if not isinstance(raw_args, dict):
                raw_args = {"value": raw_args}
            call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
            parsed_tool_calls.append(ParsedToolCall(id=call_id, name=str(name), arguments=raw_args))

    done = bool(raw_chunk.get("done", False))
    done_reason = raw_chunk.get("done_reason")
    usage = parse_usage(raw_chunk) if done else None

    return ParsedChatChunk(
        text_delta=str(text_delta),
        thinking_delta=str(thinking_delta),
        tool_calls=parsed_tool_calls,
        done=done,
        done_reason=str(done_reason) if done_reason is not None else None,
        usage=usage,
    )
