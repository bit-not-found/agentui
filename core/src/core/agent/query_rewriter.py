"""Strict temperature=0.0 Query Rewriter preventing raw/truncated sentences from hitting SearXNG.

Converts raw user prompts (with optional recent turn context) into 1-3 complete,
standalone keyword search queries, injecting the current year on comparisons
referencing "current", "standard", "latest", or "new" products/entities.
"""

from __future__ import annotations

import json
import re
from typing import Any

from core.llm.adapter import ModelCapabilities, build_chat_payload
from core.rag.query_analyzer import (
    DateTimeContext,
    decompose_search_queries,
    get_datetime_context,
    inject_comparison_year,
    sanitize_search_query,
)
from core.schemas import RunOptions

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)


def build_query_rewriter_messages(
    *,
    user_question: str,
    recent_context: str = "",
    timezone_name: str | None = None,
) -> list[dict[str, Any]]:
    """Build a strict JSON prompt rewriting a user prompt into 1-3 standalone keyword queries."""
    dt = get_datetime_context(timezone_name)
    system = (
        f"You are a strict search query rewriter. Today is {dt.date} (year {dt.year}).\n"
        "Convert the user's request into 1 to 3 complete, standalone keyword search queries "
        "for SearXNG.\n"
        "RULES:\n"
        "1. NEVER output raw conversational sentences, questions with filler ('can you tell me', "
        "'what is the difference'), or truncated sentence fragments.\n"
        "2. Each query must be 3 to 9 concise keywords and completely self-contained (resolve any "
        "pronouns like 'it'/'that' using Context).\n"
        f"3. For ANY comparison referencing 'current', 'standard', 'latest', or 'new' products "
        f"or entities, ALWAYS include the year {dt.year}.\n"
        '4. Output ONLY valid JSON: {"queries": ["query 1", "query 2"]}'
    )
    user_parts: list[str] = []
    if recent_context.strip():
        user_parts.append(f"Context:\n{recent_context.strip()[:260]}")
    user_parts.append(f"User Request:\n{user_question.strip()}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def build_query_rewriter_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    caps: ModelCapabilities,
    default_num_ctx: int,
    default_keep_alive: str,
    max_tokens: int = 180,
    think_override: bool | None = None,
) -> dict[str, Any]:
    """Build a temperature=0.0 Ollama payload for query rewriting (same num_ctx, zero reload)."""
    eff_think: bool | None = None
    if caps.supports_thinking:
        eff_think = False if (False in caps.thinking_values) else (think_override is not False)
    return build_chat_payload(
        model=model,
        messages=messages,
        tools=None,
        options=RunOptions(
            temperature=0.0,
            num_predict=max_tokens,
            num_ctx=default_num_ctx,
            keep_alive=default_keep_alive,
        ),
        default_num_ctx=default_num_ctx,
        default_keep_alive=default_keep_alive,
        think=eff_think,
        caps=caps,
        stream=True,
    )


def parse_rewritten_queries(
    raw_text: str,
    *,
    fallback_question: str,
    dt: DateTimeContext | None = None,
    max_queries: int = 3,
) -> list[str]:
    """Parse JSON `{"queries": [...]}` from the rewriter and inject comparison year."""
    eff_dt = dt or get_datetime_context()
    cleaned = (raw_text or "").strip()
    candidates: list[str] = []
    if cleaned:
        for m in _FENCE_JSON_RE.finditer(cleaned):
            candidates.append(m.group(1))
        if cleaned.startswith("{") and cleaned.endswith("}"):
            candidates.insert(0, cleaned)
        else:
            first_b = cleaned.find("{")
            last_b = cleaned.rfind("}")
            if first_b != -1 and last_b > first_b:
                candidates.append(cleaned[first_b : last_b + 1])

    extracted: list[str] = []
    seen: set[str] = set()
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        raw_list = obj.get("queries")
        if not isinstance(raw_list, list):
            continue
        for item in raw_list:
            q_raw = str(item or "").strip()
            if not q_raw:
                continue
            q_clean = sanitize_search_query(q_raw, dt=eff_dt)
            q_clean = inject_comparison_year(q_clean, eff_dt, original_prompt=fallback_question)
            norm = q_clean.lower()
            if q_clean and norm not in seen:
                seen.add(norm)
                extracted.append(q_clean)
            if len(extracted) >= max_queries:
                return extracted
        if extracted:
            return extracted

    # Deterministic keyword fallback (never returns raw conversational sentences or truncations)
    return rewrite_queries_deterministic(fallback_question, dt=eff_dt, max_queries=max_queries)


def rewrite_queries_deterministic(
    user_question: str,
    *,
    dt: DateTimeContext | None = None,
    max_queries: int = 3,
) -> list[str]:
    """Deterministic fallback producing 1-3 complete, standalone keyword queries."""
    eff_dt = dt or get_datetime_context()
    decomposed = decompose_search_queries(user_question, dt=eff_dt, max_queries=max_queries)
    out: list[str] = []
    seen: set[str] = set()
    for q in decomposed:
        sanitized = sanitize_search_query(q, dt=eff_dt)
        sanitized = inject_comparison_year(sanitized, eff_dt, original_prompt=user_question)
        norm = sanitized.lower()
        if sanitized and norm not in seen:
            seen.add(norm)
            out.append(sanitized)
        if len(out) >= max_queries:
            break
    if not out:
        fallback = sanitize_search_query(user_question, dt=eff_dt)
        if fallback:
            out.append(inject_comparison_year(fallback, eff_dt, original_prompt=user_question))
    return out
