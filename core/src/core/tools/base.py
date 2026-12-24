"""Unified Tool interface (PLAN.md section 8.1).

Every tool source (native, Open WebUI toolkit, MCP server, Agent Skill)
normalizes into this single interface so the agent run loop is agnostic
to where a tool originated.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.agent.events import RunEvent
    from core.schemas import Message


class ToolSource(StrEnum):
    NATIVE = "native"
    OWUI = "owui"
    MCP = "mcp"
    SKILL = "skill"


@dataclass
class ToolResult:
    """Normalized return value from a tool invocation."""

    ok: bool
    content: str
    error: str | None = None
    truncated: bool = False


@dataclass
class ToolContext:
    """Execution context injected into every tool run (PLAN.md section 8.1)."""

    emit: Callable[[RunEvent], Awaitable[None]]
    ask: Callable[[str, dict[str, Any]], Awaitable[Any]]
    user: dict[str, Any]
    conversation_id: str
    history: list[Message]
    valves: dict[str, Any] = field(default_factory=dict)
    source_registry: Any | None = None


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult | str]]


@dataclass
class Tool:
    """Unified tool descriptor and callable wrapper."""

    id: str
    name: str
    description: str
    parameters: dict[str, Any]
    source: ToolSource
    handler: ToolHandler
    enabled: bool = False
    requires_approval: bool = True
    compact_description: str | None = None
    compact_parameters: dict[str, Any] | None = None

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Invoke the underlying handler and normalize string outputs."""
        result = await self.handler(args, ctx)
        if isinstance(result, ToolResult):
            return result
        return ToolResult(ok=True, content=str(result))

    def to_ollama_schema(self, *, compact: bool = False) -> dict[str, Any]:
        """Convert to OpenAI / Ollama function-calling tool schema.

        When `compact=True`, uses the leaner model-facing description and parameter schema
        if defined, cutting CPU prompt prefill tokens by 4-5x while keeping small local
        models focused on the essential arguments.
        """
        desc = (self.compact_description or self.description) if compact else self.description
        params = (self.compact_parameters or self.parameters) if compact else self.parameters
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": desc,
                "parameters": params,
            },
        }
