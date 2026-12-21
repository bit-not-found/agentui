"""Persistent Per-Conversation Todo List Manager Tools.

Enables long-running tasks and multi-query deep research with durable SQLite-backed
checklists scoped by `conversation_id` (and automatically cascaded on conversation or
Incognito deletion).
"""

from __future__ import annotations

import logging
from typing import Literal

from core.agent.events import RunEvent
from core.schemas import TodoItem, TodoStatus
from core.store.repo import Repository
from core.tools.base import ToolContext, ToolResult, ToolSource
from core.tools.native import build_tool_from_callable
from core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def format_todo_list(items: list[TodoItem], *, compact: bool = False) -> str:
    """Format a conversation's persistent todo list cleanly for both agent and user."""
    if not items:
        return "📝 Todo list is empty."

    in_progress = [it for it in items if not it.done and it.status == "in_progress"]
    pending = [it for it in items if not it.done and it.status != "in_progress"]
    completed = [it for it in items if it.done or it.status == "done"]

    if compact:
        lines: list[str] = []
        for it in items:
            note_sfx = f" — {it.notes[:100]}" if it.notes else ""
            lines.append(f"#{it.id} [{it.status}] {it.emoji} {it.text}{note_sfx}")
        lines.append(
            f"Summary: {len(completed)}/{len(items)} done, "
            f"{len(in_progress)} in progress, {len(pending)} pending."
        )
        return "\n".join(lines)

    sections: list[str] = ["📋 **Conversation Todo List:**"]
    if in_progress:
        lines = ["**In Progress:**"]
        for it in in_progress:
            note = f" _({it.notes})_" if it.notes else ""
            lines.append(f"{it.id}. {it.emoji} {it.text}{note}")
        sections.append("\n".join(lines))
    if pending:
        lines = ["**Pending Items:**"]
        for it in pending:
            note = f" _({it.notes})_" if it.notes else ""
            lines.append(f"{it.id}. {it.emoji} {it.text}{note}")
        sections.append("\n".join(lines))
    if completed:
        lines = ["**Completed Items:**"]
        for it in completed:
            note = f" _({it.notes})_" if it.notes else ""
            lines.append(f"{it.id}. {it.emoji} {it.text}{note}")
        sections.append("\n".join(lines))

    sections.append(
        f"📊 **Summary:** {len(completed)}/{len(items)} completed, "
        f"{len(in_progress)} in progress, {len(pending)} pending"
    )
    return "\n\n".join(sections)


def register_todo_tools(
    registry: ToolRegistry,
    *,
    repo: Repository,
) -> None:
    """Register the persistent per-conversation Todo List Manager tools."""

    async def todo_add(
        items: str | list[str],
        notes: str = "",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """Add one or more persistent todo items for this conversation.

        Each item receives a sequential numeric ID persisted in SQLite by conversation ID
        so long-running tasks and multi-step research keep exact progress across turns.

        :param items: A single todo description string or a list of todo strings to add.
        :param notes: Optional brief context or target details attached to the new item(s).
        """
        conv_id = ctx.conversation_id if ctx is not None else "default_conversation"
        raw_list = [items] if isinstance(items, str) else list(items)
        clean_list = [str(x).strip() for x in raw_list if str(x).strip()]
        if not clean_list:
            return ToolResult(ok=False, content="No non-empty todo items provided.", error="empty")

        if ctx is not None:
            await ctx.emit(
                RunEvent.tool_status(
                    id="todo:add",
                    description=f"Adding {len(clean_list)} todo item(s)...",
                    done=False,
                )
            )

        added = await repo.add_todos(conv_id, clean_list, notes=notes, source="agent")
        all_items = await repo.list_todos(conv_id)

        if ctx is not None:
            await ctx.emit(RunEvent.todo_updated(conversation_id=conv_id, items=all_items))
            await ctx.emit(
                RunEvent.tool_status(
                    id="todo:add",
                    description=f"Added {len(added)} todo item(s).",
                    done=True,
                )
            )

        if len(added) == 1:
            header = f"✅ Added todo item #{added[0].id}: {added[0].emoji} {added[0].text}"
        else:
            added_lines = "\n".join(f"  #{it.id}: {it.emoji} {it.text}" for it in added)
            header = f"✅ Added {len(added)} todo items:\n{added_lines}"

        return ToolResult(ok=True, content=f"{header}\n\n{format_todo_list(all_items)}")

    async def todo_list(
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """Retrieve all persistent todo items for this conversation in insertion order."""
        conv_id = ctx.conversation_id if ctx is not None else "default_conversation"
        items = await repo.list_todos(conv_id)
        if ctx is not None:
            await ctx.emit(RunEvent.todo_updated(conversation_id=conv_id, items=items))
        if not items:
            return ToolResult(
                ok=True,
                content="📝 Your todo list is empty. Use `todo_add` to create tasks.",
            )
        return ToolResult(ok=True, content=format_todo_list(items))

    async def todo_update(
        item_ids: int | list[int],
        status: Literal["done", "in_progress", "pending"] = "done",
        notes: str = "",
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """Update one or more todo items by numeric ID (`done`, `in_progress`, or `pending`).

        :param item_ids: Numeric todo ID (int) or list of numeric IDs to update.
        :param status: Target status: 'done', 'in_progress', or 'pending' (default 'done').
        :param notes: Optional brief finding or progress note to record on the item(s).
        """
        conv_id = ctx.conversation_id if ctx is not None else "default_conversation"
        id_list = [item_ids] if isinstance(item_ids, int) else [int(i) for i in item_ids]
        if not id_list:
            return ToolResult(ok=False, content="No todo item IDs provided.", error="empty")

        target_status: TodoStatus = status
        updated, unchanged, not_found = await repo.update_todos(
            conv_id,
            id_list,
            status=target_status,
            notes=notes if notes.strip() else None,
        )
        all_items = await repo.list_todos(conv_id)

        if ctx is not None:
            await ctx.emit(RunEvent.todo_updated(conversation_id=conv_id, items=all_items))

        if not updated and not unchanged:
            return ToolResult(
                ok=False,
                content=(
                    f"❌ Todo item(s) not found: {', '.join(f'#{i}' for i in not_found)}. "
                    "Use `todo_list` to see available IDs."
                ),
                error="not_found",
            )

        parts: list[str] = []
        if updated:
            if len(updated) == 1:
                u = updated[0]
                parts.append(f"🎉 Updated #{u.id} -> {u.status}: {u.emoji} {u.text}")
            else:
                lines = "\n".join(f"  #{u.id}: {u.emoji} {u.text}" for u in updated)
                parts.append(f"🎉 Updated {len(updated)} items -> {target_status}:\n{lines}")
        if unchanged:
            parts.append(f"ℹ️ Already {target_status}: {', '.join(f'#{u.id}' for u in unchanged)}")
        if not_found:
            parts.append(f"❌ Not found: {', '.join(f'#{i}' for i in not_found)}")

        return ToolResult(ok=True, content="\n".join(parts) + "\n\n" + format_todo_list(all_items))

    async def todo_clear(
        completed_only: bool = False,
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """Clear completed todo items (or the entire todo list) for this conversation.

        :param completed_only: If true, delete only completed items; if false, clear all items.
        """
        conv_id = ctx.conversation_id if ctx is not None else "default_conversation"
        removed = await repo.clear_todos(conv_id, completed_only=completed_only)
        remaining = await repo.list_todos(conv_id)
        if ctx is not None:
            await ctx.emit(RunEvent.todo_updated(conversation_id=conv_id, items=remaining))
        scope = "completed" if completed_only else "all"
        return ToolResult(
            ok=True,
            content=f"🧹 Cleared {removed} {scope} todo item(s).\n\n{format_todo_list(remaining)}",
        )

    registry.register(
        build_tool_from_callable(
            todo_add,
            tool_id="native:todo_add",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            compact_description="Add 1+ persistent todo items for this conversation.",
            compact_parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ],
                        "description": "Single todo string or list of todo strings.",
                    },
                    "notes": {"type": "string", "description": "Optional brief context."},
                },
                "required": ["items"],
            },
        )
    )
    registry.register(
        build_tool_from_callable(
            todo_list,
            tool_id="native:todo_list",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            compact_description="Get all persistent todo items for this conversation.",
            compact_parameters={"type": "object", "properties": {}},
        )
    )
    registry.register(
        build_tool_from_callable(
            todo_update,
            tool_id="native:todo_update",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            compact_description="Mark todo item ID(s) done, in_progress, or pending.",
            compact_parameters={
                "type": "object",
                "properties": {
                    "item_ids": {
                        "anyOf": [
                            {"type": "integer"},
                            {"type": "array", "items": {"type": "integer"}},
                        ],
                        "description": "Numeric todo ID or list of IDs.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["done", "in_progress", "pending"],
                    },
                    "notes": {"type": "string", "description": "Optional progress note."},
                },
                "required": ["item_ids"],
            },
        )
    )
    registry.register(
        build_tool_from_callable(
            todo_clear,
            tool_id="native:todo_clear",
            source=ToolSource.NATIVE,
            enabled=True,
            requires_approval=False,
            compact_description="Clear completed or all todo items in this conversation.",
            compact_parameters={
                "type": "object",
                "properties": {"completed_only": {"type": "boolean"}},
            },
        )
    )
