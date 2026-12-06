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
