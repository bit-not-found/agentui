"""Smart CPU-aware tool router & proactive grounding planner.

On CPU-only local LLMs (e.g. 4B models at ~5 tok/s prefill), sending 4 full tool
schemas (~600-900 tokens) on every casual chat turn wastes 60-120s of prompt prefill.

This router classifies each user turn in <1ms into one of three fast paths:
  1. `direct`           — Plain chat / creative / coding / advice: sends `tools=None`
                          for instant ~4s time-to-first-token.
  2. `proactive_ground` — Clear URL, live web/recency/weather/news, or current-time
                          request: runs the exact tool immediately in Python (2-3s),
                          emits normal tool/citation SSE events, then runs ONE lean
                          grounded synthesis pass (`tools=None`).
  3. `tool_loop`        — File access, custom OWUI/MCP tools, or explicit tool-calling
                          needs: sends ONLY the relevant pre-selected tool schemas
                          into Loop 1 + Loop 2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from core.memory.store import is_memory_overview_query
from core.rag.query_analyzer import analyze_query
from core.tools.base import Tool, ToolSource

RouteMode = Literal["direct", "proactive_ground", "tool_loop"]

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_EXPLICIT_SEARCH_RE = re.compile(
    r"\b(search(?:\s+the\s+web|\s+online|\s+for)?|google|look\s+up|find\s+online|"
    r"check\s+online|browse|fetch_url|web_search|accuweather|weather\.com|"
    r"click\s+into|open\s+the\s+(?:site|website|page|link|url))\b",
    re.IGNORECASE,
)
_TIME_QUERY_RE = re.compile(
    r"\b(what\s+time\s+is\s+it|current\s+time|exact\s+time|time\s+in\s+[a-z]|"
    r"what(?:'s|\s+is)\s+today'?s\s+date|what\s+day\s+is\s+it|current_time)\b",
    re.IGNORECASE,
)
_FILE_QUERY_RE = re.compile(
    r"\b(read_file|read\s+(?:the\s+)?file|open\s+(?:the\s+)?file|load\s+file|"
    r"\.(?:txt|md|json|yaml|yml|csv|py|log|toml|ini|sql)\b|data/[a-zA-Z0-9._/-]+)\b",
    re.IGNORECASE,
)
_MEMORY_SEARCH_RE = re.compile(
    r"\b(memory_search|search\s+(?:my\s+)?(?:memory|archive|knowledge|history)|"
    r"check\s+(?:my\s+)?(?:memory|archive|notes)|offline\s+(?:archive|pages|copy)|"
    r"saved\s+(?:pages|websites|articles|memories)|what\s+did\s+we\s+(?:talk|discuss)|"
    r"do\s+you\s+remember|recall\s+from\s+(?:memory|earlier|history))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProactiveCall:
    tool_name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class RouteDecision:
    mode: RouteMode
    reason: str
    selected_tools: list[Tool] = field(default_factory=list)
    proactive_calls: list[ProactiveCall] = field(default_factory=list)
    fallback_search_query: str | None = None


def _extract_urls(text: str) -> list[str]:
    found: list[str] = []
    for match in _URL_RE.findall(text):
        cleaned = match.rstrip(".,;:!?")
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


def _clean_search_query(text: str, urls: list[str]) -> str:
    cleaned = text
    for u in urls:
        cleaned = cleaned.replace(u, " ")
    cleaned = re.sub(r"/fetch_url\b|/web_search\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or text.strip()


def route_user_turn(
    user_text: str,
    enabled_tools: list[Tool],
    *,
    enable_proactive_grounding: bool = True,
) -> RouteDecision:
    """Choose the fastest, smartest execution path for a user message."""
    if not enabled_tools:
        return RouteDecision(mode="direct", reason="no_tools_enabled")

    by_name = {t.name: t for t in enabled_tools}
    custom_tools = [t for t in enabled_tools if t.source != ToolSource.NATIVE]

    text = user_text.strip()
    urls = _extract_urls(text)
    mentions_file = bool(_FILE_QUERY_RE.search(text))
    mentions_time = bool(_TIME_QUERY_RE.search(text))
    mentions_memory = bool(_MEMORY_SEARCH_RE.search(text))
    is_mem_overview = is_memory_overview_query(text)
    explicit_search = bool(_EXPLICIT_SEARCH_RE.search(text))
    analysis = analyze_query(text)
    needs_web = explicit_search or analysis.needs_fresh or analysis.is_temporal

    # 1. File reading always goes through Loop 1 so interactive approvals work cleanly
    if mentions_file and "read_file" in by_name:
        selected = [by_name["read_file"], *custom_tools]
        return RouteDecision(
            mode="tool_loop",
            reason="file_access_requested",
            selected_tools=selected,
        )

    # 1a. Meta questions about chat history / memory / archived pages are answered directly
    # using the SQLite memory overview injected into the system prompt (never trigger web_search
    # even if the user mentions "today" or "recent"!).
    if is_mem_overview and not urls and not explicit_search and not custom_tools:
        return RouteDecision(
            mode="direct",
            reason="memory_history_overview_direct",
        )

    # 1b. Explicit offline memory / archive recall: runs instant local memory_search (<10ms)!
    if (
        enable_proactive_grounding
        and not custom_tools
        and mentions_memory
        and not urls
        and not explicit_search
        and "memory_search" in by_name
        and not by_name["memory_search"].requires_approval
    ):
        return RouteDecision(
            mode="proactive_ground",
            reason="local_memory_recall",
            selected_tools=[by_name["memory_search"]],
            proactive_calls=[ProactiveCall(tool_name="memory_search", arguments={"query": text})],
        )

    # 2. Proactive grounding for clear URL, live web/recency, or exact time queries
    if enable_proactive_grounding and not custom_tools:
        proactive: list[ProactiveCall] = []

        if urls and "fetch_url" in by_name and not by_name["fetch_url"].requires_approval:
            focus = _clean_search_query(text, urls)
            for u in urls[:2]:
                proactive.append(
                    ProactiveCall(
                        tool_name="fetch_url",
                        arguments={"url": u, "question": focus, "follow_links": True},
                    )
                )
            # Only fall back to web_search if the fetched URL(s) fail (e.g. HTTP 403),
            # instead of unconditionally running a slow extra web search on every URL!
            fallback_query: str | None = None
            if (
                "web_search" in by_name
                and not by_name["web_search"].requires_approval
                and len(focus.split()) >= 3
            ):
                fallback_query = focus
            return RouteDecision(
                mode="proactive_ground",
                reason="explicit_url_grounding",
                selected_tools=[by_name["fetch_url"]],
                proactive_calls=proactive,
                fallback_search_query=fallback_query,
            )

        if (
            mentions_time
            and not needs_web
            and "current_time" in by_name
            and not by_name["current_time"].requires_approval
        ):
            # If the user asks about a specific timezone/city, let the model pick the IANA zone
            # with ONLY current_time attached (~45 tokens instead of 900!).
            if re.search(r"\b(?:in|for|at)\s+[A-Z][a-z]+", text):
                return RouteDecision(
                    mode="tool_loop",
                    reason="timezone_lookup",
                    selected_tools=[by_name["current_time"]],
                )
            proactive.append(ProactiveCall(tool_name="current_time", arguments={"timezone": "UTC"}))
            return RouteDecision(
                mode="proactive_ground",
                reason="current_time_grounding",
                selected_tools=[by_name["current_time"]],
                proactive_calls=proactive,
            )

        if needs_web and "web_search" in by_name and not by_name["web_search"].requires_approval:
            query = _clean_search_query(text, urls)
            proactive.append(
                ProactiveCall(
                    tool_name="web_search",
                    arguments={"query": query, "deep": True},
                )
            )
            return RouteDecision(
                mode="proactive_ground",
                reason=f"web_recency_grounding ({analysis.fresh_reason or 'search'})",
                selected_tools=[by_name["web_search"]],
                proactive_calls=proactive,
            )

    # 3. If proactive grounding is disabled (or custom OWUI/MCP tools are active),
    # still pre-select ONLY the relevant tools instead of dumping all schemas.
    if urls or needs_web or mentions_time or custom_tools:
        selected: list[Tool] = list(custom_tools)
        if urls and "fetch_url" in by_name:
            selected.append(by_name["fetch_url"])
        if needs_web and "web_search" in by_name:
            selected.append(by_name["web_search"])
        if mentions_time and "current_time" in by_name:
            selected.append(by_name["current_time"])
        if selected:
            return RouteDecision(
                mode="tool_loop",
                reason="preselected_tools",
                selected_tools=selected,
            )

    # 4. General chat / advice / creative / coding: ZERO tool schema bloat!
    return RouteDecision(mode="direct", reason="direct_chat_no_tools_needed")
