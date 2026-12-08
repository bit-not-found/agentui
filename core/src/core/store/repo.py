"""Data access layer for conversations, typed-part messages, runs, presets, and settings."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from pydantic import TypeAdapter

from core.schemas import (
    Conversation,
    ConversationDetail,
    Message,
    MessagePart,
    Preset,
    PresetConfig,
    RunOptions,
    RunRecord,
    RunStatus,
    UsageInfo,
)
from core.store.db import Database

_PARTS_ADAPTER = TypeAdapter(list[MessagePart])


def _now_ms() -> int:
    return int(time.time() * 1000)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _build_fts_query(query: str) -> str | None:
    """Convert raw user search text into a safe FTS5 MATCH expression."""
    tokens = [tok.strip() for tok in query.split() if tok.strip()]
    if not tokens:
        return None
    escaped = ['"' + tok.replace('"', '""') + '"*' for tok in tokens]
    return " ".join(escaped)


class Repository:
    """Async repository backed by SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------

    async def ensure_default_preset(
        self,
        *,
        default_model: str,
        default_num_ctx: int,
        default_keep_alive: str,
        default_max_steps: int,
    ) -> Preset:
        existing = await self.get_preset("default")
        if existing is not None:
            return existing

        config = PresetConfig(
            model=default_model,
            options=RunOptions(
                num_ctx=default_num_ctx,
                keep_alive=default_keep_alive,
            ),
            max_steps=default_max_steps,
        )
        preset = Preset(id="default", name="default", config=config)
        async with self._db.write_lock:
            await self._db.conn.execute(
                "INSERT OR IGNORE INTO presets (id, name, config) VALUES (?, ?, ?)",
                (preset.id, preset.name, preset.config.model_dump_json()),
            )
            await self._db.conn.commit()
        return preset

    async def get_preset(self, preset_ref: str) -> Preset | None:
        cursor = await self._db.conn.execute(
            "SELECT id, name, config FROM presets WHERE id = ? OR name = ?",
            (preset_ref, preset_ref),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return Preset(
            id=row["id"],
            name=row["name"],
            config=PresetConfig.model_validate_json(row["config"]),
        )

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    async def create_conversation(
        self,
        *,
        title: str | None = None,
        preset_id: str = "default",
    ) -> Conversation:
        now = _now_ms()
        conv = Conversation(
            id=_new_id("conv"),
            title=(title or "New Chat").strip() or "New Chat",
            preset_id=preset_id,
            created_at=now,
            updated_at=now,
            archived=False,
        )
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO conversations (id, title, preset_id, created_at, updated_at, archived)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conv.id, conv.title, conv.preset_id, conv.created_at, conv.updated_at, 0),
            )
            await self._db.conn.commit()
        return conv

    async def list_conversations(
        self,
        *,
        q: str | None = None,
        limit: int = 200,
        offset: int = 0,
        include_archived: bool = False,
    ) -> list[Conversation]:
        archived_clause = "" if include_archived else "AND c.archived = 0"
        params: list[Any] = []

        if q and q.strip():
            fts_query = _build_fts_query(q.strip())
            like_pattern = f"%{q.strip()}%"
            if fts_query:
                sql = f"""
                    SELECT DISTINCT
                        c.id, c.title, c.preset_id, c.created_at, c.updated_at, c.archived
                    FROM conversations c
                    LEFT JOIN messages_fts f ON f.conversation_id = c.id
                    WHERE (c.title LIKE ? OR c.id IN (
                        SELECT conversation_id FROM messages_fts WHERE messages_fts MATCH ?
                    ))
                    {archived_clause}
                    ORDER BY c.updated_at DESC
                    LIMIT ? OFFSET ?
                """
                params = [like_pattern, fts_query, limit, offset]
            else:
                sql = f"""
                    SELECT c.id, c.title, c.preset_id, c.created_at, c.updated_at, c.archived
                    FROM conversations c
                    WHERE c.title LIKE ?
                    {archived_clause}
                    ORDER BY c.updated_at DESC
                    LIMIT ? OFFSET ?
                """
                params = [like_pattern, limit, offset]
        else:
            where = "" if include_archived else "WHERE c.archived = 0"
            sql = f"""
                SELECT c.id, c.title, c.preset_id, c.created_at, c.updated_at, c.archived
                FROM conversations c
                {where}
                ORDER BY c.updated_at DESC
                LIMIT ? OFFSET ?
            """
            params = [limit, offset]

        cursor = await self._db.conn.execute(sql, params)
        rows = await cursor.fetchall()
        return [self._row_to_conversation(r) for r in rows]

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        cursor = await self._db.conn.execute(
            """
            SELECT id, title, preset_id, created_at, updated_at, archived
            FROM conversations WHERE id = ?
            """,
            (conversation_id,),
        )
        row = await cursor.fetchone()
        return self._row_to_conversation(row) if row is not None else None

    async def get_conversation_detail(self, conversation_id: str) -> ConversationDetail | None:
        conv = await self.get_conversation(conversation_id)
        if conv is None:
            return None
        messages = await self.get_messages(conversation_id)
        return ConversationDetail(**conv.model_dump(), messages=messages)

    async def update_conversation(
        self,
        conversation_id: str,
        *,
        title: str | None = None,
        preset_id: str | None = None,
        archived: bool | None = None,
    ) -> Conversation | None:
        existing = await self.get_conversation(conversation_id)
        if existing is None:
            return None

        new_title = title.strip() if title is not None else existing.title
        new_preset = preset_id if preset_id is not None else existing.preset_id
        new_archived = archived if archived is not None else existing.archived
        # Preserve original chronological ordering on title-only renames so older chats
        # stay in their real date group instead of jumping unexpectedly to the top.
        title_only_edit = title is not None and preset_id is None and archived is None
        new_updated_at = existing.updated_at if title_only_edit else _now_ms()

        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                UPDATE conversations
                SET title = ?, preset_id = ?, archived = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, new_preset, int(new_archived), new_updated_at, conversation_id),
            )
            await self._db.conn.commit()

        return Conversation(
            id=existing.id,
            title=new_title,
            preset_id=new_preset,
            created_at=existing.created_at,
            updated_at=new_updated_at,
            archived=new_archived,
        )

    async def delete_conversation(self, conversation_id: str) -> bool:
        """Permanently delete a conversation when manually requested by the user.

        Cleans up conversation messages, FTS rows, rolling summaries, and episode memories
        belonging exclusively to this chat, while preserving durable user facts and
        offline archived Markdown web pages.
        """
        async with self._db.write_lock:
            await self._db.conn.execute(
                "DELETE FROM messages_fts WHERE conversation_id = ?",
                (conversation_id,),
            )
            # Clean up episodic memories tied to this manually deleted conversation
            cursor_ep = await self._db.conn.execute(
                "SELECT id FROM memory_documents WHERE kind = 'episode' AND conversation_id = ?",
                (conversation_id,),
            )
            ep_ids = [str(r["id"]) for r in await cursor_ep.fetchall()]
            for ep_id in ep_ids:
                await self._db.conn.execute(
                    "DELETE FROM memory_chunks_fts WHERE document_id = ?",
                    (ep_id,),
                )
                await self._db.conn.execute(
                    "DELETE FROM memory_documents WHERE id = ?",
                    (ep_id,),
                )
            cursor = await self._db.conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            await self._db.conn.commit()
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    async def add_message(
        self,
        *,
        conversation_id: str,
        role: str,
        parts: list[MessagePart],
        parent_id: str | None = None,
        model: str | None = None,
        usage: UsageInfo | None = None,
        message_id: str | None = None,
    ) -> Message:
        now = _now_ms()
        msg = Message(
            id=message_id or _new_id("msg"),
            conversation_id=conversation_id,
            parent_id=parent_id,
            role=role,  # type: ignore[arg-type]
            parts=parts,
            model=model,
            usage=usage,
            created_at=now,
        )
        parts_json = _PARTS_ADAPTER.dump_json(msg.parts).decode("utf-8")
        usage_json = msg.usage.model_dump_json(exclude_none=True) if msg.usage else None
        plain_text = msg.plain_text()

        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO messages
                    (id, conversation_id, parent_id, role, parts, model, usage, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.id,
                    msg.conversation_id,
                    msg.parent_id,
                    msg.role,
                    parts_json,
                    msg.model,
                    usage_json,
                    msg.created_at,
                ),
            )
            if plain_text:
                await self._db.conn.execute(
                    """
                    INSERT INTO messages_fts (message_id, conversation_id, text_content)
                    VALUES (?, ?, ?)
                    """,
                    (msg.id, msg.conversation_id, plain_text),
                )
            await self._db.conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, msg.conversation_id),
            )
            await self._db.conn.commit()
        return msg

    async def get_messages(self, conversation_id: str) -> list[Message]:
        cursor = await self._db.conn.execute(
            """
            SELECT id, conversation_id, parent_id, role, parts, model, usage, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (conversation_id,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_message(r) for r in rows]

    async def get_latest_message_id(self, conversation_id: str) -> str | None:
        cursor = await self._db.conn.execute(
            """
            SELECT id FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """,
            (conversation_id,),
        )
        row = await cursor.fetchone()
        return str(row["id"]) if row is not None else None

    async def load_thread(self, conversation_id: str, leaf_message_id: str) -> list[Message]:
        """Load the linear ancestor chain ending at `leaf_message_id`.

        Supports edit-and-fork branching via `parent_id` (PLAN.md section 6).
        Falls back to chronological conversation order if parent links are absent.
        """
        all_messages = await self.get_messages(conversation_id)
        by_id = {m.id: m for m in all_messages}
        leaf = by_id.get(leaf_message_id)
        if leaf is None:
            return all_messages

        chain: list[Message] = []
        visited: set[str] = set()
        curr: Message | None = leaf
        while curr is not None and curr.id not in visited:
            visited.add(curr.id)
            chain.append(curr)
            curr = by_id.get(curr.parent_id) if curr.parent_id else None
        chain.reverse()
        return chain

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    async def create_run(self, *, run_id: str, conversation_id: str) -> RunRecord:
        now = _now_ms()
        record = RunRecord(
            id=run_id,
            conversation_id=conversation_id,
            status="running",
            started_at=now,
            ended_at=None,
            steps=0,
            error=None,
        )
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO runs (id, conversation_id, status, started_at, ended_at, steps, error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.conversation_id,
                    record.status,
                    record.started_at,
                    None,
                    0,
                    None,
                ),
            )
            await self._db.conn.commit()
        return record

    async def finish_run(
        self,
        run_id: str,
        *,
        status: RunStatus,
        steps: int,
        error: str | None = None,
    ) -> None:
        now = _now_ms()
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                UPDATE runs
                SET status = ?, ended_at = ?, steps = ?, error = ?
                WHERE id = ?
                """,
                (status, now, steps, error, run_id),
            )
            await self._db.conn.commit()

    async def fail_orphaned_running_runs(self) -> int:
        """Mark stale 'running' rows from a prior crashed/reloaded process as 'error'."""
        now = _now_ms()
        async with self._db.write_lock:
            cursor = await self._db.conn.execute(
                """
                UPDATE runs
                SET status = 'error',
                    ended_at = ?,
                    error = COALESCE(error, 'Server restarted while run was in progress')
                WHERE status = 'running'
                """,
                (now,),
            )
            await self._db.conn.commit()
            return cursor.rowcount

    async def get_run(self, run_id: str) -> RunRecord | None:
        cursor = await self._db.conn.execute(
            """
            SELECT id, conversation_id, status, started_at, ended_at, steps, error
            FROM runs WHERE id = ?
            """,
            (run_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return RunRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            status=row["status"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            steps=row["steps"],
            error=row["error"],
        )

    async def update_message_parts(
        self,
        message_id: str,
        parts: list[MessagePart],
    ) -> None:
        """Persist updated typed parts (e.g. tool_call status or citations) for a message."""
        parts_json = _PARTS_ADAPTER.dump_json(parts).decode("utf-8")
        async with self._db.write_lock:
            await self._db.conn.execute(
                "UPDATE messages SET parts = ? WHERE id = ?",
                (parts_json, message_id),
            )
            await self._db.conn.commit()

    async def record_tool_call(
        self,
        *,
        call_id: str,
        run_id: str,
        message_id: str,
        name: str,
        source: str,
        arguments: dict[str, Any],
        result: str,
        ok: bool,
        approved_by: str,
        duration_ms: int,
    ) -> None:
        """Record a tool execution audit row in SQLite (PLAN.md section 12 & 17)."""
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT OR REPLACE INTO tool_calls (
                    id, run_id, message_id, name, source,
                    arguments, result, ok, approved_by, duration_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    run_id,
                    message_id,
                    name,
                    source,
                    json.dumps(arguments, ensure_ascii=False),
                    result,
                    int(ok),
                    approved_by,
                    duration_ms,
                ),
            )
            await self._db.conn.commit()

    # ------------------------------------------------------------------
    # Row mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_conversation(row: Any) -> Conversation:
        return Conversation(
            id=row["id"],
            title=row["title"],
            preset_id=row["preset_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            archived=bool(row["archived"]),
        )

    @staticmethod
    def _row_to_message(row: Any) -> Message:
        parts = _PARTS_ADAPTER.validate_json(row["parts"])
        usage = UsageInfo.model_validate_json(row["usage"]) if row["usage"] else None
        return Message(
            id=row["id"],
            conversation_id=row["conversation_id"],
            parent_id=row["parent_id"],
            role=row["role"],
            parts=parts,
            model=row["model"],
            usage=usage,
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Settings helpers
    # ------------------------------------------------------------------

    async def get_setting(self, key: str) -> Any | None:
        cursor = await self._db.conn.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = await cursor.fetchone()
        return json.loads(row["value"]) if row is not None else None

    async def set_setting(self, key: str, value: Any) -> None:
        async with self._db.write_lock:
            await self._db.conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, json.dumps(value)),
            )
            await self._db.conn.commit()
