"""Abstracted Short-Thinking All-Tools Orchestrator Layer (`think=True` when supported).

Why this works cleanly on local thinking models (Qwen3 / Qwen3.5 / Opus-distilled GGUFs):
- Passing `think=False` to thinking-trained local models causes them to dump raw
  chain-of-thought ("Let me analyze the user's request...") directly into the visible reply.
- Instead, this abstracted planning layer lets the model think VERY briefly (1-2 concise
  lines inside its hidden `thinking` channel), outputs ONLY a compact JSON execution plan,
  and hands a short abstracted Planner Brief + executed RAG/tool/Council results to the
  final Chairperson agent (Loop 2) that writes the clean user-facing answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from core.llm.adapter import ModelCapabilities, build_chat_payload
from core.rag.query_analyzer import get_datetime_context
from core.schemas import RunOptions
from core.tools.base import Tool

_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)
_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)

# Ultra-compact tool hints for known tools so ALL tools fit in ~130-165 tokens total
_TOOL_HINTS: dict[str, str] = {
    "web_search": (
        "web_search(query, deep=false|true): Live search (deep=true for research/lists/lyrics)."
    ),
    "deep_research": (
        "deep_research(topic, angles?, max_queries?): Extensive multi-angle web research "
        "gathering diverse sources and returning clear per-source summaries."
    ),
    "fetch_url": "fetch_url(url, question): Read full webpage & archive offline.",
    "memory_search": "memory_search(query, kind?): Deep MEMORILLA past-chat & archive search.",
    "current_time": "current_time(timezone?): Exact live clock.",
    "read_file": "read_file(path): Read workspace file.",
    "media_curate": (
        "media_curate(query, media_type=auto|movie|tv|anime|youtube, titles=[4-6 picks], "
        "shelf_title?): Render movie/TV/anime/YouTube poster cards via local Media Curator."
    ),
    "media_search": "media_search(query, provider=flixhq|curd): Search local Media Curator.",
    "media_mylist": "media_mylist(action=list|add|remove, title?, provider?): Manage My List.",
    "media_youtube": "media_youtube(limit?): Latest local YouTube feed videos.",
    "consult_council": (
        "consult_council(topic, models?): Convene 3-stage local LLM Council (perspectives + "
        "anonymized peer ranking) for tough decisions, debates, or multi-angle reviews."
    ),
    "todo_add": "todo_add(items, notes?): Add 1+ persistent conversation todo item(s).",
    "todo_list": "todo_list(): Read this conversation's persistent todo checklist.",
    "todo_update": (
        "todo_update(item_ids, status=done|in_progress|pending, notes?): Update todo(s)."
    ),
    "todo_clear": "todo_clear(completed_only=false|true): Clear completed or all todos.",
    "load_skill": "load_skill(name): Load full instructions for an enabled Agent Skill.",
    "read_skill_resource": "read_skill_resource(name, path): Read skill reference/script/asset.",
    "create_skill": (
        "create_skill(name, description, body, slash_command?, category?): Save new Agent Skill."
    ),
    "generate_word_doc": (
        "generate_word_doc(title, content, filename?): Generate styled .docx file."
    ),
    "generate_excel_file": (
        "generate_excel_file(filename, data_json, sheet_name?): Generate styled .xlsx workbook."
    ),
    "generate_pptx_file": (
        "generate_pptx_file(filename, title, slides_content, theme?): Generate 16:9 .pptx deck."
    ),
    "generate_pdf_doc": "generate_pdf_doc(title, content, filename?): Generate print-ready .pdf.",
    "export_document": (
        "export_document(title, content, format=docx|xlsx|pptx|pdf|md|csv|json|txt): Export file."
    ),
}


@dataclass(frozen=True)
class PlannedToolCall:
    tool_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class OrchestratorPlan:
    action: Literal["direct", "tools"]
    calls: list[PlannedToolCall] = field(default_factory=list)
    reason: str = ""


def build_compact_tool_catalog(tools: Sequence[Tool]) -> str:
    """Format ALL enabled tools into a compact, CPU-friendly catalog (~15-22 tokens each)."""
    lines: list[str] = []
    for tool in tools:
        hint = _TOOL_HINTS.get(tool.name)
        if hint:
            lines.append(f"- {hint}")
            continue
        props = (tool.compact_parameters or tool.parameters).get("properties", {})
        arg_sig = ", ".join(list(props.keys())[:5])
        desc = " ".join((tool.compact_description or tool.description).split())[:110]
        lines.append(f"- {tool.name}({arg_sig}): {desc}")
    return "\n".join(lines)


def build_orchestrator_messages(
    *,
    user_question: str,
    all_tools: Sequence[Tool],
    memory_context: str = "",
    recent_turn_hint: str = "",
    timezone_name: str | None = None,
    incognito: bool = False,
) -> list[dict[str, Any]]:
    """Build an ultra-lean prompt (~140 tokens) for the quick no-think orchestrator."""
    dt = get_datetime_context(timezone_name)
    catalog = build_compact_tool_catalog(all_tools)
    if incognito:
        system = (
            "You are a fast tool & RAG orchestrator (abstracted planning layer) for an "
            "off-the-record private 18+ Incognito session (zero memory, zero archive, unfiltered "
            "search). Keep hidden thinking VERY short (1-2 brief sentences max), then output "
            "ONLY ONE JSON object:\n"
            '{"action":"direct"} OR '
            '{"action":"tools","calls":[{"tool":"name","args":{...}}],"reason":"short"}\n'
            f"Today: {dt.date} ({dt.day_name}).\n"
            "Rules:\n"
            "1. Pick 1-4 complementary tools ONLY from the list below; never answer or refuse.\n"
            "2. For ANY movie/film/TV/anime/YouTube recommendation, call `media_curate` "
            'passing `media_type` and `titles: ["Title 1", ...]` (4-6 tailored picks).\n'
            "3. NEVER run one vague sweeping search for multi-part topics: split EVERY aspect/"
            "subtopic into its own focused `web_search` call (2-4 distinct queries in parallel); "
            "use `fetch_url` for explicit URLs, `todo_*` for checklists/plans. Return "
            '`{"action":"direct"}` when no live lookup is needed.\n\n'
            f"Tools:\n{catalog}"
        )
    else:
        system = (
            "You are a fast tool & RAG orchestrator (abstracted planning layer before the final "
            "Chairperson agent). Keep your hidden thinking VERY short (1-2 brief sentences max), "
            "then output ONLY ONE JSON object:\n"
            '{"action":"direct"} OR '
            '{"action":"tools","calls":[{"tool":"name","args":{...}}],"reason":"short"}\n'
            f"Today: {dt.date} ({dt.day_name}).\n"
            "Rules:\n"
            "1. Pick 1-4 complementary tools ONLY from the list below; never answer here.\n"
            "2. For ANY movie/film/TV/anime/YouTube recommendation, ALWAYS call `media_curate` "
            'passing `media_type` and `titles: ["Title 1", ...]` (4-6 tailored picks) so poster '
            "cards render! Omit `titles` only for URLs, Continue Watching, or YouTube feed.\n"
            "3. MULTI-QUERY TARGETED SEARCH: NEVER issue one sweeping search when the user asks "
            "about multiple things, angles, or comparisons. Dispatch 2-4 SEPARATE, focused "
            "`web_search` calls in parallel — ONE targeted query per specific subtopic/angle "
            "(for reception/reviews ALWAYS split into critic scores/awards, player backlash/"
            "user score/complaints, and sales/business). For follow-up questions, ALWAYS carry "
            "the active subject from `Context:` into each `web_search` query.\n"
            "4. ONLY SEARCH WHEN NEEDED: If your reasoning determines the question can be "
            "answered accurately from general knowledge, conversation context, or verified Memory "
            'without external lookup, return {"action":"direct"}. Only dispatch `web_search` '
            "calls when fresh, current, or unverified external facts are actually required. "
            "Use `todo_*` for task checklists and `consult_council` for debates.\n\n"
            f"Tools:\n{catalog}"
        )

    user_sections: list[str] = []
    if memory_context.strip() and not incognito:
        # Compact 300-char slot glance keeps orchestrator prefill 3x faster on CPU
        user_sections.append(f"Memory:\n{memory_context.strip()[:300]}")
    if recent_turn_hint.strip():
        user_sections.append(f"Context:\n{recent_turn_hint.strip()[:180]}")
    user_sections.append(f"Question:\n{user_question.strip()}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_sections)},
    ]


def build_orchestrator_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    caps: ModelCapabilities,
    default_num_ctx: int,
    default_keep_alive: str,
    max_tokens: int = 300,
    think_override: bool | None = None,
) -> dict[str, Any]:
    """Construct a short-thinking abstracted Ollama `/api/chat` payload with zero weight reload.

    IMPORTANT:
    - Passes `think=True` whenever `caps.supports_thinking` (unless user explicitly set
      `think_override=False`) so thinking-trained local models keep their reasoning cleanly
      inside the hidden `thinking` channel instead of leaking analysis into visible output.
    - Keeps `num_ctx` IDENTICAL to the active chat run's `default_num_ctx` so Ollama NEVER
      unloads & reloads model weights between orchestration and final Chairperson synthesis!
    """
    eff_think: bool | None = None
    if caps.supports_thinking:
        eff_think = think_override is not False

    orch_options = RunOptions(
        temperature=0.0,
        num_predict=max_tokens,
        num_ctx=default_num_ctx,
        keep_alive=default_keep_alive,
    )
    payload = build_chat_payload(
        model=model,
        messages=messages,
        tools=None,
        options=orch_options,
        default_num_ctx=default_num_ctx,
        default_keep_alive=default_keep_alive,
        think=eff_think,
        caps=caps,
        stream=True,
    )
    return payload


def _extract_json_objects(raw_text: str) -> list[dict[str, Any]]:
    """Extract candidate JSON objects from raw orchestrator output (clean or fenced)."""
    cleaned = raw_text.strip()
    if not cleaned:
        return []

    candidates: list[str] = []
    for match in _FENCE_JSON_RE.finditer(cleaned):
        candidates.append(match.group(1))
    for match in _INLINE_TOOL_CALL_RE.finditer(cleaned):
        candidates.append(match.group(1))
    if cleaned.startswith("{") and cleaned.endswith("}"):
        candidates.insert(0, cleaned)
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(cleaned[first_brace : last_brace + 1])

    parsed: list[dict[str, Any]] = []
    seen_raw: set[str] = set()
    for cand in candidates:
        if cand in seen_raw:
            continue
        seen_raw.add(cand)
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                parsed.append(obj)
        except json.JSONDecodeError:
            continue
    return parsed


def parse_orchestrator_plan(
    raw_text: str,
    *,
    allowed_tools: dict[str, Tool],
    max_calls: int = 4,
) -> OrchestratorPlan | None:
    """Validate and normalize the quick no-think orchestrator's JSON plan."""
    objects = _extract_json_objects(raw_text)
    if not objects:
        return None

    for obj in objects:
        # Format A: {"action": "direct", ...}
        action = str(obj.get("action") or "").strip().lower()
        reason = str(obj.get("reason") or "").strip()[:160]
        if action in ("direct", "answer", "none"):
            return OrchestratorPlan(action="direct", calls=[], reason=reason)

        # Format B: {"action": "tools", "calls": [{"tool": "...", "args": {...}}]}
        raw_calls = obj.get("calls")
        if raw_calls is None and isinstance(obj.get("tool"), str):
            raw_calls = [{"tool": obj["tool"], "args": obj.get("args") or obj.get("arguments")}]
        elif raw_calls is None and isinstance(obj.get("name"), str):
            raw_calls = [{"tool": obj["name"], "args": obj.get("arguments") or obj.get("args")}]

        if isinstance(raw_calls, list):
            validated: list[PlannedToolCall] = []
            seen_keys: set[str] = set()
            for item in raw_calls:
                if not isinstance(item, dict):
                    continue
                tname = str(item.get("tool") or item.get("name") or "").strip()
                if not tname or tname not in allowed_tools:
                    continue
                args = item.get("args") if isinstance(item.get("args"), dict) else None
                if args is None:
                    args = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
                sig = f"{tname}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
                if sig in seen_keys:
                    continue
                seen_keys.add(sig)
                validated.append(PlannedToolCall(tool_name=tname, arguments=args))
                if len(validated) >= max_calls:
                    break

            if validated:
                return OrchestratorPlan(action="tools", calls=validated, reason=reason)
            if action == "tools":
                return OrchestratorPlan(action="direct", calls=[], reason=reason)

    return None
