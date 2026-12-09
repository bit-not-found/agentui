"""Smart CPU-aware tool router: `/search` instant grounding + model-driven thinking tool use.

This router classifies each user turn in <1ms into one of three fast paths:
  1. `proactive_ground` — Explicit `/search <query>` command (instant deterministic web
                          search + 1-call Loop 2 synthesis), explicit pasted URLs
                          (`fetch_url`), explicit offline memory lookup, or exact UTC time.
  2. `tool_loop`        — Model-driven thinking & intelligent tool use: attaches ONLY the
                          ultra-compact relevant tool schema(s) (~55 tokens for `web_search`)
                          so the model thinks first, crafts an optimized keyword query,
                          decides when/what to search, and answers from grounded results.
  3. `direct`           — Pure casual chat, greetings, self-contained coding/creative prompts,
                          or meta-history overview: sends `tools=None` for instant response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from core.memory.store import is_memory_overview_query
from core.rag.query_analyzer import analyze_query
from core.tools.base import Tool, ToolSource

RouteMode = Literal["direct", "proactive_ground", "tool_loop"]

_SLASH_SEARCH_RE = re.compile(r"^/(?:search|web)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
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
_PERSONAL_SELF_RE = re.compile(
    r"\b(am\s+i|do\s+i|did\s+i|my\s+name|my\s+laptop|my\s+setup|about\s+me|who\s+am\s+i)\b",
    re.IGNORECASE,
)
_FACTUAL_OR_LOOKUP_RE = re.compile(
    r"\b("
    r"who\s+(?:is|was|are|founded|created|invented|owns|runs|won)\b"
    r"|when\s+(?:did|was|will|is)\b"
    r"|where\s+(?:is|are|can\s+i\s+(?:buy|find|get|visit))\b"
    r"|what\s+(?:is|are)\s+(?:the\s+)?(?:specs?|specifications?|price|cost|population|"
    r"capital|release|version|difference|best|top|biggest|largest|fastest|review|reviews)\b"
    r"|how\s+(?:does|do)\s+[a-z0-9][a-z0-9._-]{2,}\s+(?:work|compare|perform)\b"
    r"|how\s+much\s+(?:does|is|cost)\b"
    r"|(?:compare|comparison|versus|\bvs\.?\b)\b"
    r"|(?:specs?|specifications?|benchmark|benchmarks|review|reviews|pricing|release\s+date|"
    r"changelog|documentation|docs\s+for|github\s+repo)\b"
    r"|(?:best|top)\s+\d+\b"
    r"|(?:best|top)\s+[a-z]+\s+(?:in|near|around|under|for\s+20\d\d)\b"
    r"|tell\s+me\s+about\s+[A-Z0-9]"
    r")",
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
    effective_user_text: str | None = None


def parse_slash_command(text: str) -> tuple[str | None, str]:
    """Parse explicit user slash commands like `/search <query>`."""
    stripped = text.strip()
    match = _SLASH_SEARCH_RE.match(stripped)
    if match:
        return "search", (match.group(1) or "").strip()
    return None, stripped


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
    cleaned = re.sub(r"^/(?:search|web)\b", " ", cleaned, flags=re.IGNORECASE)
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
    slash_cmd, clean_text = parse_slash_command(user_text)
    if not enabled_tools:
        return RouteDecision(
            mode="direct",
            reason="no_tools_enabled",
            effective_user_text=clean_text if slash_cmd else None,
        )

    by_name = {t.name: t for t in enabled_tools}
    custom_tools = [t for t in enabled_tools if t.source != ToolSource.NATIVE]

    text = user_text.strip()

    # 0. Explicit `/search <query>` command: invokes the fast proactive search path directly!
    if slash_cmd == "search":
        if not clean_text:
            return RouteDecision(
                mode="direct",
                reason="empty_slash_search",
                effective_user_text=text,
            )
        cmd_urls = _extract_urls(clean_text)
        if (
            enable_proactive_grounding
            and cmd_urls
            and "fetch_url" in by_name
            and not by_name["fetch_url"].requires_approval
        ):
            focus = _clean_search_query(clean_text, cmd_urls)
            proactive_urls = [
                ProactiveCall(
                    tool_name="fetch_url",
                    arguments={"url": u, "question": focus, "follow_links": True},
                )
                for u in cmd_urls[:2]
            ]
            fb_q = (
                focus
                if (
                    "web_search" in by_name
                    and not by_name["web_search"].requires_approval
                    and len(focus.split()) >= 3
                )
                else None
            )
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_search_url",
                selected_tools=[by_name["fetch_url"]],
                proactive_calls=proactive_urls,
                fallback_search_query=fb_q,
                effective_user_text=clean_text,
            )

        if "web_search" in by_name:
            if enable_proactive_grounding and not by_name["web_search"].requires_approval:
                return RouteDecision(
                    mode="proactive_ground",
                    reason="slash_search_command",
                    selected_tools=[by_name["web_search"]],
                    proactive_calls=[
                        ProactiveCall(
                            tool_name="web_search",
                            arguments={"query": clean_text, "deep": True},
                        )
                    ],
                    effective_user_text=clean_text,
                )
            return RouteDecision(
                mode="tool_loop",
                reason="slash_search_tool_loop",
                selected_tools=[by_name["web_search"], *custom_tools],
                effective_user_text=clean_text,
            )

    urls = _extract_urls(text)
    mentions_file = bool(_FILE_QUERY_RE.search(text))
    mentions_time = bool(_TIME_QUERY_RE.search(text))
    mentions_memory = bool(_MEMORY_SEARCH_RE.search(text))
    is_mem_overview = is_memory_overview_query(text)
    explicit_search = bool(_EXPLICIT_SEARCH_RE.search(text))
    is_personal_self = bool(_PERSONAL_SELF_RE.search(text))
    analysis = analyze_query(text)
    needs_web = explicit_search or analysis.needs_fresh or analysis.is_temporal
    may_benefit_from_search = (not is_personal_self) and bool(_FACTUAL_OR_LOOKUP_RE.search(text))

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

    # 2. Explicit pasted URLs or exact UTC time: instant proactive grounding
    if enable_proactive_grounding and not custom_tools:
        if urls and "fetch_url" in by_name and not by_name["fetch_url"].requires_approval:
            focus = _clean_search_query(text, urls)
            proactive_url_calls = [
                ProactiveCall(
                    tool_name="fetch_url",
                    arguments={"url": u, "question": focus, "follow_links": True},
                )
                for u in urls[:2]
            ]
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
                proactive_calls=proactive_url_calls,
                fallback_search_query=fallback_query,
            )

        if (
            mentions_time
            and not needs_web
            and "current_time" in by_name
            and not by_name["current_time"].requires_approval
        ):
            if re.search(r"\b(?:in|for|at)\s+[A-Z][a-z]+", text):
                return RouteDecision(
                    mode="tool_loop",
                    reason="timezone_lookup",
                    selected_tools=[by_name["current_time"]],
                )
            return RouteDecision(
                mode="proactive_ground",
                reason="current_time_grounding",
                selected_tools=[by_name["current_time"]],
                proactive_calls=[
                    ProactiveCall(tool_name="current_time", arguments={"timezone": "UTC"})
                ],
            )

    # 3. Model-driven thinking & intelligent tool calling (default when `/search` is NOT used!):
    # Attach ONLY the lean relevant tool(s) (~55 tokens for web_search) so the model thinks
    # first, decides whether a search is needed, and crafts an optimized search query!
    if urls or needs_web or may_benefit_from_search or mentions_time or custom_tools:
        selected_tools: list[Tool] = list(custom_tools)
        if urls and "fetch_url" in by_name:
            selected_tools.append(by_name["fetch_url"])
        if (needs_web or may_benefit_from_search) and "web_search" in by_name:
            selected_tools.append(by_name["web_search"])
        if mentions_time and "current_time" in by_name:
            selected_tools.append(by_name["current_time"])
        if selected_tools:
            reason = (
                f"model_driven_web_search ({analysis.fresh_reason or 'search'})"
                if needs_web
                else (
                    "model_driven_factual_search"
                    if may_benefit_from_search
                    else "preselected_tools"
                )
            )
            return RouteDecision(
                mode="tool_loop",
                reason=reason,
                selected_tools=selected_tools,
            )

    # 4. General casual chat / advice / creative / coding: ZERO tool schema bloat!
    return RouteDecision(mode="direct", reason="direct_chat_no_tools_needed")
