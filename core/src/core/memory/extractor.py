"""Zero-LLM-overhead deterministic memory & history extractors for fast CPU execution.

Extracts:
1. Durable user facts & preferences (`kind="fact"`) from explicit user statements.
2. Compact episodic memory digests (`kind="episode"`) of completed Q&A turns.
3. Rolling conversation history summaries so long multi-turn chats stay inside `num_ctx`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.schemas import CitationPart, Message, TextPart

_FACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "user_name",
        re.compile(
            r"\b(?:my name is|call me|i'?m called)\s+([A-Za-z][A-Za-z0-9 _'-]{1,40})",
            re.IGNORECASE,
        ),
    ),
    (
        "user_location",
        re.compile(
            r"\b(?:i live in|i'?m (?:from|in|based in|located in))\s+"
            r"([A-Za-z][A-Za-z0-9 ,._'-]{2,60})",
            re.IGNORECASE,
        ),
    ),
    (
        "user_preference",
        re.compile(
            r"\b(?:i prefer|my favorite|i always use|i like using|i dislike)\s+"
            r"([^.!?\n]{3,110})",
            re.IGNORECASE,
        ),
    ),
    (
        "user_environment",
        re.compile(
            r"\b(?:i(?:'m| am) (?:running|using|on)|my (?:machine|laptop|pc|os|system) is)\s+"
            r"([^.!?\n]{3,110})",
            re.IGNORECASE,
        ),
    ),
    (
        "user_project",
        re.compile(
            r"\b(?:i(?:'m| am) (?:building|working on)|my project is)\s+"
            r"([^.!?\n]{3,120})",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_remember",
        re.compile(
            r"\b(?:remember that|don'?t forget(?: that)?|keep in mind(?: that)?|"
            r"note that|save to memory:?)\s+([^.\n]{4,180})",
            re.IGNORECASE,
        ),
    ),
]

_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|who|where|when|why|how|can|could|would|do|does|did|is|are|search)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedFact:
    """A durable personal/project fact extracted from a user message."""

    key: str
    title: str
    content: str
    importance: float = 1.35


def extract_user_facts(user_text: str) -> list[ExtractedFact]:
    """Deterministically extract explicit durable user facts/preferences in <0.5ms."""
    cleaned = user_text.strip()
    if not cleaned or len(cleaned) < 6:
        return []

    facts: list[ExtractedFact] = []
    seen_keys: set[str] = set()

    # Split into sentences so questions don't falsely trigger declarative fact patterns
    sentences = re.split(r"(?<=[.!?\n])\s+", cleaned)
    for sentence in sentences:
        sent = sentence.strip()
        if not sent or sent.endswith("?"):
            continue
        for key_prefix, pattern in _FACT_PATTERNS:
            match = pattern.search(sent)
            if not match:
                continue
            val = match.group(1).strip(" .,:;\"'")
            if len(val) < 2:
                continue
            # Avoid capturing question fragments
            if key_prefix != "explicit_remember" and _QUESTION_START_RE.match(sent):
                continue

            if key_prefix == "user_name":
                fact_key = "fact:user_name"
                title = "User Name"
                body = f"The user's name is {val}."
                imp = 1.6
            elif key_prefix == "user_location":
                fact_key = "fact:user_location"
                title = "User Location"
                body = f"The user is located in {val}."
                imp = 1.5
            elif key_prefix == "explicit_remember":
                norm = re.sub(r"[^a-z0-9]+", "_", val.lower()).strip("_")[:36]
                fact_key = f"fact:remember:{norm}"
                title = f"Remembered: {val[:48]}"
                body = val
                imp = 1.65
            else:
                norm = re.sub(r"[^a-z0-9]+", "_", val.lower()).strip("_")[:36]
                fact_key = f"fact:{key_prefix}:{norm}"
                title = key_prefix.replace("_", " ").title()
                body = sent[:220]
                imp = 1.35

            if fact_key not in seen_keys:
                seen_keys.add(fact_key)
                facts.append(ExtractedFact(key=fact_key, title=title, content=body, importance=imp))

    return facts


def build_episode_digest(
    *,
    user_text: str,
    assistant_text: str,
    citations: list[CitationPart] | None = None,
) -> tuple[str, str] | None:
    """Create a compact (title, content) episodic memory for cross-conversation recall."""
    q = " ".join(user_text.strip().split())
    a = assistant_text.strip()
    if len(q) < 4 or len(a) < 16:
        return None

    # Skip trivial one-word greetings
    if q.lower() in {"hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "bye"}:
        return None

    title = q[:72].rstrip() + ("..." if len(q) > 72 else "")
    # Condense assistant text to its most informative first ~650 chars on clean line boundary
    condensed_a = re.sub(r"\n{3,}", "\n\n", a)
    if len(condensed_a) > 650:
        cut = condensed_a[:650]
        nl = cut.rfind("\n")
        condensed_a = (cut[:nl] if nl > 320 else cut).rstrip() + "..."

    lines = [f"Q: {q[:260]}", f"A: {condensed_a}"]
    if citations:
        urls: list[str] = []
        for cit in citations:
            if cit.source and cit.source not in urls:
                urls.append(cit.source)
            if len(urls) >= 4:
                break
        if urls:
            lines.append("Sources: " + ", ".join(urls))

    return title, "\n".join(lines)


def summarize_older_messages(messages: list[Message], *, max_chars: int = 1100) -> str:
    """Build a crisp rolling summary of older conversation turns without extra LLM latency."""
    if not messages:
        return ""

    bullet_lines: list[str] = []
    pending_user: str | None = None

    for msg in messages:
        if msg.role == "user":
            text = " ".join(p.text for p in msg.parts if isinstance(p, TextPart)).strip()
            if text:
                pending_user = " ".join(text.split())[:140]
        elif msg.role == "assistant":
            text = " ".join(p.text for p in msg.parts if isinstance(p, TextPart)).strip()
            if not text:
                continue
            clean_a = " ".join(text.split())[:190]
            if pending_user:
                bullet_lines.append(f"- Asked: {pending_user} -> Answered: {clean_a}")
                pending_user = None
            else:
                bullet_lines.append(f"- Assistant: {clean_a}")

    if pending_user:
        bullet_lines.append(f"- User noted: {pending_user}")

    if not bullet_lines:
        return ""

    # Keep newest older turns preferentially within budget
    kept: list[str] = []
    total = 0
    for line in reversed(bullet_lines):
        if kept and total + len(line) + 1 > max_chars:
            break
        kept.append(line)
        total += len(line) + 1
    kept.reverse()
    return "\n".join(kept)
