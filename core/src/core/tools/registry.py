"""Unified ToolRegistry (PLAN.md section 8.1).

In milestone C1, no tools are registered yet; the registry provides the exact
extension point consumed by the agent run loop in C2–C5.
"""

from __future__ import annotations

import fnmatch
from typing import Any

from core.schemas import PresetConfig
from core.tools.base import Tool


class ToolRegistry:
    """In-memory registry of all normalized tools across all sources."""

    def __init__(self) -> None:
        self._by_id: dict[str, Tool] = {}
        self._by_name: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register or replace a tool."""
        existing = self._by_id.get(tool.id)
        if existing is not None and self._by_name.get(existing.name) is existing:
            del self._by_name[existing.name]
        self._by_id[tool.id] = tool
        self._by_name[tool.name] = tool

    def unregister(self, tool_id: str) -> None:
        """Remove a tool by its stable id."""
        tool = self._by_id.pop(tool_id, None)
        if tool is not None and self._by_name.get(tool.name) is tool:
            del self._by_name[tool.name]

    def get(self, name: str) -> Tool | None:
        """Look up a tool by model-facing name."""
        return self._by_name.get(name)

    def get_by_id(self, tool_id: str) -> Tool | None:
        """Look up a tool by stable id."""
        return self._by_id.get(tool_id)

    def list_tools(self) -> list[Tool]:
        """Return all registered tools in deterministic order."""
        return sorted(self._by_id.values(), key=lambda t: (t.source.value, t.name))

    def enabled_for(self, preset: PresetConfig) -> list[Tool]:
        """Return enabled tools allowed by the given preset.

        If `preset.allowed_tools` is non-empty, each entry is matched as either
        an exact tool id/name or a glob pattern (`fnmatch`).
        """
        enabled = [t for t in self.list_tools() if t.enabled]
        if not enabled:
            return []
        if not preset.allowed_tools:
            return enabled

        selected: list[Tool] = []
        for tool in enabled:
            for pattern in preset.allowed_tools:
                if fnmatch.fnmatch(tool.id, pattern) or fnmatch.fnmatch(tool.name, pattern):
                    selected.append(tool)
                    break
        return selected

    @staticmethod
    def schemas(tools: list[Tool], *, compact: bool = False) -> list[dict[str, Any]]:
        """Serialize a list of tools to Ollama/OpenAI function schemas."""
        return [t.to_ollama_schema(compact=compact) for t in tools]
