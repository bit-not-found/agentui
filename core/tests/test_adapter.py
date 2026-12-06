"""Tests for the single Ollama-version-specific adapter module."""

from __future__ import annotations

from core.llm.adapter import (
    build_chat_payload,
    messages_to_ollama,
    parse_capabilities,
    parse_chat_chunk,
    resolve_think_param,
)
from core.schemas import (
    Message,
    RunOptions,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
)


def test_parse_capabilities_suns3t_and_llama() -> None:
    suns3t_show = {
        "thinking": {"values": [True], "default": True},
        "capabilities": ["completion", "tools", "thinking"],
        "model_info": {"qwen3.context_length": 40960},
    }
    caps = parse_capabilities(show_payload=suns3t_show)
    assert caps.supports_thinking is True
    assert caps.supports_tools is True
    assert caps.thinking_default is True
    assert caps.context_length == 40960

    llama_show = {
        "thinking": {"values": [False], "default": False},
        "capabilities": ["completion", "tools"],
        "model_info": {"llama.context_length": 131072},
    }
    llama_caps = parse_capabilities(show_payload=llama_show)
    assert llama_caps.supports_thinking is False
    assert llama_caps.supports_tools is True
    assert llama_caps.context_length == 131072


def test_resolve_think_param_gates_non_thinking_models() -> None:
    thinking_caps = parse_capabilities(
        show_payload={"capabilities": ["completion", "thinking"], "thinking": {"values": [True]}}
    )
    non_thinking_caps = parse_capabilities(
        show_payload={"capabilities": ["completion", "tools"], "thinking": {"values": [False]}}
    )

    assert resolve_think_param(None, thinking_caps) is None
    assert resolve_think_param(True, thinking_caps) is True
    assert resolve_think_param(False, thinking_caps) is False

    # Never send think to models without thinking capability (avoids Ollama HTTP 400).
    assert resolve_think_param(True, non_thinking_caps) is None
    assert resolve_think_param(False, non_thinking_caps) is None


def test_build_chat_payload_options_and_think() -> None:
    non_thinking_caps = parse_capabilities(show_payload={"capabilities": ["completion"]})
    payload = build_chat_payload(
        model="llama3.2:1b",
        messages=[{"role": "user", "content": "hi"}],
        options=RunOptions(temperature=0.3, num_predict=32, keep_alive="5m"),
        default_num_ctx=4096,
        think=True,
        caps=non_thinking_caps,
    )
    assert payload["model"] == "llama3.2:1b"
    assert payload["stream"] is True
    assert payload["keep_alive"] == "5m"
    assert payload["options"] == {"num_ctx": 4096, "temperature": 0.3, "num_predict": 32}
    assert "think" not in payload
    assert "tools" not in payload


def test_messages_to_ollama_conversion_and_thinking_policy() -> None:
    history = [
        Message(
            id="m1",
            conversation_id="c1",
            role="user",
            parts=[TextPart(text="What time is it?")],
            created_at=1,
        ),
        Message(
            id="m2",
            conversation_id="c1",
            parent_id="m1",
            role="assistant",
            parts=[
                ThinkingPart(text="Need to call current_time."),
                ToolCallPart(id="tc1", name="current_time", arguments={"timezone": "UTC"}),
                TextPart(text=""),
            ],
            created_at=2,
        ),
        Message(
            id="m3",
            conversation_id="c1",
            parent_id="m2",
            role="tool",
            parts=[ToolResultPart(call_id="tc1", ok=True, content="2026-12-05T12:00:00Z")],
            created_at=3,
        ),
    ]

    without_thinking = messages_to_ollama(
        history, system_prompt="Be concise.", include_thinking=False
    )
    assert without_thinking[0] == {"role": "system", "content": "Be concise."}
    assert without_thinking[1] == {"role": "user", "content": "What time is it?"}
    assert "thinking" not in without_thinking[2]
    assert without_thinking[2]["tool_calls"][0]["function"]["name"] == "current_time"
    assert without_thinking[3] == {
        "role": "tool",
        "content": "2026-12-05T12:00:00Z",
        "tool_name": "current_time",
    }

    with_thinking = messages_to_ollama(history, include_thinking=True)
    assert with_thinking[1]["thinking"] == "Need to call current_time."


def test_parse_chat_chunk_usage_and_tokens_per_sec() -> None:
    # Real final chunk shape from Ollama 0.40.7 probe
    final_chunk = {
        "model": "suns3t:latest",
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
        "total_duration": 8216514454,
        "load_duration": 4651525224,
        "prompt_eval_count": 12,
        "prompt_eval_cached_count": 4,
        "prompt_eval_duration": 918719000,
        "eval_count": 20,
        "eval_duration": 2644265000,
    }
    parsed = parse_chat_chunk(final_chunk)
    assert parsed.done is True
    assert parsed.usage is not None
    assert parsed.usage.prompt_tokens == 12
    assert parsed.usage.completion_tokens == 20
    assert parsed.usage.total_tokens == 32
    assert parsed.usage.prompt_cached_tokens == 4
    assert parsed.usage.tokens_per_sec == 7.56
    assert parsed.usage.load_duration_ms == 4651.53
    assert parsed.usage.eval_duration_ms == 2644.26
