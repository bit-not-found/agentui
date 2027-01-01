"""Answer-completion detection, seam stitching, and continuation prompt builders.

Ensures local LLMs finish their complete planned answers instead of stopping mid-sentence,
mid-markdown (`**Use Case`), inside an unclosed code fence, or after exhausting `num_predict`
inside `<think>` reasoning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_PLAN_ITEM_RE = re.compile(
    r"^\s*(?:\d{1,2})[.)]\s+(?:\*\*)?([^\n*]{3,80})(?:\*\*)?",
    re.MULTILINE,
)
_BODY_SECTION_NUM_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(\d{1,2})[.)]\s+\S",
    re.MULTILINE,
)
_TRAILING_DANGLING_WORD_RE = re.compile(
    r"(?:^|\s)(?:and|or|but|the|a|an|to|of|in|for|with|by|from|as|that|which|because|"
    r"while|when|if|such\s+as|including|versus|vs)\s*$",
    re.IGNORECASE,
)
_VISIBLE_PLAN_MARKER_RE = re.compile(
    r"(?:\bplan\s*:|\blet'?s\s+write\s+it\.?|\boutline\s*:)",
    re.IGNORECASE,
)
_TERMINAL_PUNCT = (".", "!", "?", "`", '"', "'", ")", "]", "}", "|", "—", "…")


@dataclass(frozen=True)
class CompletionCheckResult:
    """Diagnosis of whether a model's response stopped prematurely."""

    incomplete: bool
    reason: str = "complete"
    mode: str = "none"  # "none" | "draft_from_thinking" | "continue_partial"
    planned_sections: list[str] = field(default_factory=list)


def _extract_planned_sections(text: str) -> list[str]:
    """Extract numbered outline items (`1. Foo`, `2. Bar`, ...) from a planning block."""
    if not text:
        return []
    items: list[str] = []
    for m in _PLAN_ITEM_RE.finditer(text):
        title = m.group(1).strip().rstrip(":.- ")
        if title:
            items.append(title)
    return items[:10]


def _has_unclosed_code_fence(text: str) -> bool:
    """Return True if an odd number of Markdown triple-backtick fences exist."""
    fences = re.findall(r"(?m)^\s*```", text)
    return (len(fences) % 2) == 1


def _has_unclosed_bold_on_last_line(text: str) -> bool:
    """Return True if the final non-empty line has an unclosed `**` bold span (`**Use Case`)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    last = lines[-1]
    # Ignore pure horizontal rules like `***`
    if set(last) <= {"*", "-", "_", " "}:
        return False
    return (last.count("**") % 2) == 1


def _ends_with_dangling_heading_or_label(text: str) -> bool:
    """Return True if the response stops right on a bare heading/number/colon with no body."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    last = lines[-1].strip()
    if re.match(r"^#{1,6}\s+\S", last):
        return True
    if re.match(r"^\d{1,2}[.)]\s*$", last):
        return True
    return len(last) <= 80 and last.endswith(":") and len(lines) >= 2


def _ends_mid_sentence(text: str) -> bool:
    """Return True when a substantial prose answer ends abruptly mid-clause."""
    stripped = text.rstrip()
    if len(stripped) < 120:
        return False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return False
    last = lines[-1]
    # Markdown table rows, links, or short list items with punctuation are fine
    if last.startswith("|") and last.endswith("|"):
        return False
    if last.endswith((",", ";", "(", "[", "{", "\\")):
        return True
    if _TRAILING_DANGLING_WORD_RE.search(last):
        return True
    # Unclosed opening parenthesis or bracket on the final line
    if last.count("(") > last.count(")") or last.count("[") > last.count("]"):
        return True
    # Long prose paragraph ending with no terminal punctuation at all
    return (
        len(last) >= 65
        and not last.startswith(("-", "*", "•"))
        and not last.endswith(_TERMINAL_PUNCT)
    )


def detect_incomplete_answer(
    text: str,
    *,
    thinking: str = "",
    done_reason: str | None = None,
) -> CompletionCheckResult:
    """Inspect model output + `done_reason` to decide if seamless continuation is needed."""
    stripped = (text or "").strip()
    think_stripped = (thinking or "").strip()
    reason_norm = (done_reason or "").strip().lower()

    # Extract any explicit numbered plan from thinking or a leaked visible plan preamble
    plan_source = think_stripped
    if not plan_source and _VISIBLE_PLAN_MARKER_RE.search(stripped[:600]):
        plan_source = stripped[:600]
    planned = _extract_planned_sections(plan_source)

    # 1. Model exhausted `num_predict` before writing any visible answer
    if not stripped:
        if think_stripped and reason_norm in {"length", "thinking_budget"}:
            return CompletionCheckResult(
                incomplete=True,
                reason="exhausted_budget_in_thinking",
                mode="draft_from_thinking",
                planned_sections=planned,
            )
        return CompletionCheckResult(incomplete=False, reason="empty", mode="none")

    # 2. Ollama explicitly signaled `done_reason == "length"`
    if reason_norm == "length":
        return CompletionCheckResult(
            incomplete=True,
            reason="hit_token_limit",
            mode="continue_partial",
            planned_sections=planned,
        )

    # 3. Structural Markdown cut-off (unclosed code block, unclosed `**Use Case`, bare heading)
    if _has_unclosed_code_fence(stripped):
        return CompletionCheckResult(
            incomplete=True,
            reason="unclosed_code_fence",
            mode="continue_partial",
            planned_sections=planned,
        )
    if _has_unclosed_bold_on_last_line(stripped):
        return CompletionCheckResult(
            incomplete=True,
            reason="unclosed_bold_marker",
            mode="continue_partial",
            planned_sections=planned,
        )
    if _ends_with_dangling_heading_or_label(stripped):
        return CompletionCheckResult(
            incomplete=True,
            reason="dangling_heading_or_label",
            mode="continue_partial",
            planned_sections=planned,
        )
    if _ends_mid_sentence(stripped):
        return CompletionCheckResult(
            incomplete=True,
            reason="cut_mid_sentence",
            mode="continue_partial",
            planned_sections=planned,
        )

    # 4. Numbered plan in thinking / preamble clearly left unfinished (e.g., planned 4+, wrote 1)
    if len(planned) >= 3 and len(stripped) >= 60:
        # Look after any visible plan preamble when counting written sections
        body_part = stripped
        plan_marker = _VISIBLE_PLAN_MARKER_RE.search(stripped[:600])
        if plan_marker:
            # Find where the body begins after the plan list
            split_idx = stripped.find("\n\n", plan_marker.end())
            if split_idx != -1:
                body_part = stripped[split_idx:]
        written_nums = [int(m.group(1)) for m in _BODY_SECTION_NUM_RE.finditer(body_part)]
        if written_nums and max(written_nums) <= 1 and len(planned) >= 3:
            return CompletionCheckResult(
                incomplete=True,
                reason="unfinished_numbered_plan",
                mode="continue_partial",
                planned_sections=planned,
            )

    return CompletionCheckResult(
        incomplete=False,
        reason="complete",
        mode="none",
        planned_sections=planned,
    )


def compute_continuation_delta(existing: str, continuation: str) -> str:
    """Strip any repeated seam prefix from `continuation` so it appends cleanly to `existing`."""
    if not continuation:
        return ""
    if not existing:
        return continuation

    cont = continuation
    # Strip polite filler preambles if the model starts with "Sure, continuing from..."
    cont = re.sub(
        r"^(?:(?:sure|certainly|of\s+course)[,!.\s]*)?"
        r"(?:here\s+is\s+the\s+continuation|continuing\s+from[^:\n]*|continuation)"
        r"[,:\s—-]*\n+",
        "",
        cont,
        flags=re.IGNORECASE,
    )

    # Check exact character overlap between tail of `existing` and head of `cont` (up to 100 chars)
    tail_window = existing[-100:]
    max_ov = min(len(tail_window), len(cont))
    best_ov = 0
    for ov in range(max_ov, 2, -1):
        if tail_window[-ov:] == cont[:ov]:
            best_ov = ov
            break
    if best_ov == 0:
        # Match when `existing` ended with a bold marker and `cont` echoed it after a newline
        # (e.g., `**Use Case` -> `\n**Use Case:**`)
        cont_lstrip = cont.lstrip(" \t\r\n")
        tail_rstrip = tail_window.rstrip(" \t\r\n")
        max_ov2 = min(len(tail_rstrip), len(cont_lstrip))
        for ov in range(max_ov2, 3, -1):
            if tail_rstrip[-ov:] == cont_lstrip[:ov]:
                cont = cont_lstrip[ov:]
                best_ov = -1
                break
    elif best_ov > 0:
        cont = cont[best_ov:]

    if not cont:
        return ""

    # Preserve clean spacing if existing ended mid-word vs cleanly before a new word
    if (
        existing[-1].isalnum()
        and cont[0].isalnum()
        and not existing[-1].isspace()
        and not existing.endswith(("**", "`", "(", "[", "/", "-"))
        and len(cont) >= 2
        and cont[0].isupper()
        and not existing[-1].isupper()
    ):
        return f" {cont}"
    return cont


def build_draft_from_thinking_messages(
    *,
    base_messages: list[dict[str, Any]],
    thinking_plan: str,
    planned_sections: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build messages that convert a finished `<think>` plan directly into the visible answer."""
    plan_excerpt = thinking_plan.strip()[-1400:]
    sections_hint = ""
    if planned_sections:
        sections_hint = " Cover every planned section: " + "; ".join(planned_sections[:8]) + "."
    return [
        *base_messages,
        {
            "role": "assistant",
            "content": f"[Internal outline ready — switching to final answer]\n{plan_excerpt}",
        },
        {
            "role": "user",
            "content": (
                "Write the complete, polished final answer in clean Markdown now."
                f"{sections_hint} Do not repeat planning notes or meta-commentary; finish all "
                "sections thoroughly."
            ),
        },
    ]


def build_continue_partial_messages(
    *,
    base_messages: list[dict[str, Any]],
    partial_text: str,
    planned_sections: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build an append-only KV-cache-warm continuation prompt starting from the exact cut point."""
    tail_preview = partial_text[-90:].replace("\n", " ")
    plan_hint = ""
    if planned_sections:
        plan_hint = (
            " Make sure all remaining planned sections are fully completed ("
            + ", ".join(planned_sections[:8])
            + ")."
        )
    return [
        *base_messages,
        {"role": "assistant", "content": partial_text},
        {
            "role": "user",
            "content": (
                f"Your response stopped abruptly at: `{tail_preview}`\n"
                "Continue seamlessly from that exact character and finish the entire answer."
                f"{plan_hint} Do NOT repeat anything already written, do NOT restart from the "
                "beginning, and do NOT print planning meta-commentary."
            ),
        },
    ]
