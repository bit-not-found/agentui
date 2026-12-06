"""Tests for the unified Tool interface and ToolRegistry extension points (PLAN.md 8.1)."""

from __future__ import annotations

from core.schemas import PresetConfig
from core.tools.base import Tool, ToolContext, ToolResult, ToolSource
from core.tools.registry import ToolRegistry


async def test_empty_registry_returns_no_tools() -> None:
    registry = ToolRegistry()
    assert registry.list_tools() == []
    assert registry.enabled_for(PresetConfig()) == []
    assert registry.schemas([]) == []


async def test_registry_register_filter_and_invoke() -> None:
    async def echo_handler(args: dict[str, str], ctx: ToolContext) -> str:
        return f"{ctx.conversation_id}:{args['msg']}"

    tool = Tool(
        id="native:echo",
        name="echo",
        description="Echoes text",
        parameters={
            "type": "object",
            "properties": {"msg": {"type": "string"}},
            "required": ["msg"],
        },
        source=ToolSource.NATIVE,
        handler=echo_handler,
        enabled=True,
        requires_approval=False,
    )
    disabled_tool = Tool(
        id="owui:secret_tool",
        name="secret_tool",
        description="Disabled by default",
        parameters={"type": "object", "properties": {}},
        source=ToolSource.OWUI,
        handler=echo_handler,
        enabled=False,
        requires_approval=True,
    )

    registry = ToolRegistry()
    registry.register(tool)
    registry.register(disabled_tool)

    assert registry.get("echo") is tool
    assert registry.enabled_for(PresetConfig()) == [tool]
    assert registry.enabled_for(PresetConfig(allowed_tools=["native:*"])) == [tool]
    assert registry.enabled_for(PresetConfig(allowed_tools=["mcp:*"])) == []

    schemas = registry.schemas([tool])
    assert schemas == [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Echoes text",
                "parameters": tool.parameters,
            },
        }
    ]

    async def _noop_emit(_ev):
        return None

    async def _noop_ask(_kind, _payload):
        return True

    ctx = ToolContext(
        emit=_noop_emit,
        ask=_noop_ask,
        user={"id": "local"},
        conversation_id="conv_123",
        history=[],
    )
    result = await tool.run({"msg": "hello"}, ctx)
    assert result == ToolResult(ok=True, content="conv_123:hello")
