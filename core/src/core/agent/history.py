"""Sliding-window conversation history manager with persistent rolling summaries.

Prevents long multi-turn conversations from overflowing `num_ctx=4096` or blowing up
CPU prefill times by:
  1. Keeping the newest turns verbatim within strict message-count and character budgets.
  2. Rolling older turns deterministically into `conversation_summaries` in SQLite (<2ms).
  3. Preserving tool-call / tool-result pair integrity at the sliding window boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.memory.extractor import summarize_older_messages
from core.memory.store import MemoryStore
from core.schemas import Message, TextPart, ToolCallPart, ToolResultPart

_INLINE_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Remove any inline `<think>...</think>` blocks so stale reasoning never enters Stage 1."""
    if not text:
        return ""
    cleaned = _INLINE_THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


@dataclass(frozen=True)
class PreparedHistory:
    """Compacted thread ready for fast local LLM inference."""

    recent_messages: list[Message]
    rolling_summary: str
    compacted_count: int


def _message_char_cost(msg: Message) -> int:
    total = 0
    for p in msg.parts:
        if isinstance(p, TextPart):
            total += len(p.text)
        elif isinstance(p, ToolResultPart):
            total += min(len(p.content), 1200)
        elif isinstance(p, ToolCallPart):
            total += 80
    return max(total, 16)


def _strip_prior_tool_noise(
    history: list[Message],
    *,
    max_prior_assistant_chars: int = 900,
) -> list[Message]:
    """Keep prior user/assistant turns clean by dropping bulky tool rows from older turns.

    Preserves the newest message untouched while stripping intermediate `role="tool"`
    blobs and pure tool-call stubs from previous turns so multi-turn CPU prefill stays
    3-5x faster and stale search outputs never pollute new queries.
    """
    if len(history) <= 1:
        return list(history)
    cleaned: list[Message] = []
    for msg in history[:-1]:
        if msg.role == "tool":
            continue
        if msg.role == "assistant":
            text_parts = [p for p in msg.parts if isinstance(p, TextPart) and p.text.strip()]
            if not text_parts:
                # Skip pure tool-call-only assistant stub messages from earlier turns
                continue
            joined = strip_think_blocks("\n".join(p.text.strip() for p in text_parts))
            if not joined:
                continue
            if len(joined) > max_prior_assistant_chars:
                joined = joined[:max_prior_assistant_chars].rstrip() + "..."
            cleaned.append(msg.model_copy(update={"parts": [TextPart(text=joined)]}))
            continue
        cleaned.append(msg)
    cleaned.append(history[-1])
    return cleaned


async def prepare_conversation_history(
    *,
    conversation_id: str,
    history: list[Message],
    memory_store: MemoryStore | None,
    window_messages: int = 8,
    max_chars: int = 4200,
    summary_max_chars: int = 900,
    strip_prior_tools: bool = False,
    max_prior_assistant_chars: int = 900,
) -> PreparedHistory:
    """Split a long conversation thread into a compact rolling summary + verbatim recent window."""
    if not history:
        return PreparedHistory(recent_messages=[], rolling_summary="", compacted_count=0)

    working_history = (
        _strip_prior_tool_noise(history, max_prior_assistant_chars=max_prior_assistant_chars)
        if strip_prior_tools
        else history
    )

    # Walk backwards from the newest message (always keeping at least the newest message)
    kept_rev: list[Message] = []
    used_chars = 0
    for msg in reversed(working_history):
        cost = _message_char_cost(msg)
        if kept_rev and (len(kept_rev) >= window_messages or used_chars + cost > max_chars):
            break
        kept_rev.append(msg)
        used_chars += cost

    recent = list(reversed(kept_rev))
    # Never start the verbatim window with an orphaned `role="tool"` message
    while len(recent) > 1 and recent[0].role == "tool":
        recent.pop(0)

    split_idx = len(working_history) - len(recent)
    older = working_history[:split_idx]
    if not older:
        return PreparedHistory(recent_messages=recent, rolling_summary="", compacted_count=0)

    last_older_id = older[-1].id
    summary_text = ""

    if memory_store is not None:
        cached = await memory_store.get_conversation_summary(conversation_id)
        if cached is not None and cached[1] == len(older) and cached[2] == last_older_id:
            summary_text = cached[0]

    if not summary_text:
        summary_text = summarize_older_messages(older, max_chars=summary_max_chars)
        if memory_store is not None and summary_text:
            await memory_store.save_conversation_summary(
                conversation_id=conversation_id,
                summary_text=summary_text,
                covered_message_count=len(older),
                covered_until_message_id=last_older_id,
            )

    return PreparedHistory(
        recent_messages=recent,
        rolling_summary=summary_text,
        compacted_count=len(older),
    )
