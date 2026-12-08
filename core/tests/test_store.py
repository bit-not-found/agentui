"""Tests for SQLite migrations, FTS5 conversation search, branching, and persistence."""

from __future__ import annotations

from pathlib import Path

from core.schemas import TextPart, ThinkingPart, UsageInfo
from core.store.db import Database
from core.store.repo import Repository


async def test_migrations_and_persistence_across_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"

    db = Database(db_file)
    await db.open()
    repo = Repository(db)
    await repo.ensure_default_preset(
        default_model="suns3t:latest",
        default_num_ctx=4096,
        default_keep_alive="10m",
        default_max_steps=6,
    )

    conv = await repo.create_conversation(title="Johannesburg Weather")
    m1 = await repo.add_message(
        conversation_id=conv.id,
        role="user",
        parts=[TextPart(text="What is the weather in Johannesburg today?")],
    )
    m2 = await repo.add_message(
        conversation_id=conv.id,
        parent_id=m1.id,
        role="assistant",
        parts=[
            ThinkingPart(text="I have no weather tool yet."),
            TextPart(text="Sunny and warm in Johannesburg."),
        ],
        model="suns3t:latest",
        usage=UsageInfo(completion_tokens=6, tokens_per_sec=8.4),
    )
    await db.close()

    # Re-open database (simulates server restart) and confirm migrations are idempotent.
    db2 = Database(db_file)
    await db2.open()
    repo2 = Repository(db2)

    detail = await repo2.get_conversation_detail(conv.id)
    assert detail is not None
    assert detail.title == "Johannesburg Weather"
    assert [m.id for m in detail.messages] == [m1.id, m2.id]
    assert detail.messages[1].usage is not None
    assert detail.messages[1].usage.tokens_per_sec == 8.4

    # FTS5 search handles normal queries and special characters safely.
    hits = await repo2.list_conversations(q="Sunny")
    assert [c.id for c in hits] == [conv.id]

    safe_special = await repo2.list_conversations(q='Johannesburg? "warm" -rain')
    assert isinstance(safe_special, list)

    await db2.close()


async def test_branching_load_thread(tmp_path: Path) -> None:
    db = Database(tmp_path / "branch.db")
    await db.open()
    repo = Repository(db)
    await repo.ensure_default_preset(
        default_model="suns3t:latest",
        default_num_ctx=4096,
        default_keep_alive="10m",
        default_max_steps=6,
    )
    conv = await repo.create_conversation(title="Branch test")

    u1 = await repo.add_message(
        conversation_id=conv.id, role="user", parts=[TextPart(text="Root question")]
    )
    a1 = await repo.add_message(
        conversation_id=conv.id, parent_id=u1.id, role="assistant", parts=[TextPart(text="Ans A")]
    )
    a2 = await repo.add_message(
        conversation_id=conv.id, parent_id=u1.id, role="assistant", parts=[TextPart(text="Ans B")]
    )
    u2_b = await repo.add_message(
        conversation_id=conv.id, parent_id=a2.id, role="user", parts=[TextPart(text="Followup B")]
    )

    branch_a = await repo.load_thread(conv.id, a1.id)
    branch_b = await repo.load_thread(conv.id, u2_b.id)
    assert [m.id for m in branch_a] == [u1.id, a1.id]
    assert [m.id for m in branch_b] == [u1.id, a2.id, u2_b.id]

    await db.close()


async def test_rename_preserves_order_and_manual_delete_cleans_only_episodes(
    tmp_path: Path,
) -> None:
    """Title renames preserve chronological grouping; manual delete keeps durable facts."""
    from core.memory.store import MemoryStore

    db = Database(tmp_path / "manual_del.db")
    await db.open()
    repo = Repository(db)
    mem = MemoryStore(db, knowledge_dir=tmp_path / "knowledge")
    await repo.ensure_default_preset(
        default_model="suns3t:latest",
        default_num_ctx=4096,
        default_keep_alive="10m",
        default_max_steps=6,
    )

    conv = await repo.create_conversation(title="Original Title")
    original_updated = conv.updated_at

    # Title-only rename keeps updated_at stable so older chats don't jump groups
    renamed = await repo.update_conversation(conv.id, title="Clean Inline Name")
    assert renamed is not None
    assert renamed.title == "Clean Inline Name"
    assert renamed.updated_at == original_updated

    # Store both a durable user fact and a conversation episode tied to this chat
    await mem.ingest_turn(
        conversation_id=conv.id,
        message_id="msg_1",
        user_text="My name is Sam and I live in Cape Town.",
        assistant_text="Great to meet you Sam! Cape Town is awesome.",
    )
    assert len(await mem.list_documents(kind="fact")) >= 2
    assert len(await mem.list_documents(kind="episode")) == 1

    # Manual deletion removes the conversation + its episode, while keeping durable user facts
    assert await repo.delete_conversation(conv.id) is True
    assert await repo.get_conversation(conv.id) is None
    assert len(await mem.list_documents(kind="episode")) == 0
    assert len(await mem.list_documents(kind="fact")) >= 2

    await db.close()
