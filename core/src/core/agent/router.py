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
from core.rag.query_analyzer import analyze_query, decompose_search_queries
from core.tools.base import Tool, ToolSource

RouteMode = Literal["direct", "proactive_ground", "tool_loop"]

_SLASH_SEARCH_RE = re.compile(r"^/(?:search|web)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_SLASH_RESEARCH_RE = re.compile(r"^/research(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_SLASH_ARCHIVE_RE = re.compile(r"^/(?:archive|memory|mem)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_SLASH_MEDIA_RE = re.compile(r"^/media(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_SLASH_COUNCIL_RE = re.compile(r"^/cou?ncil(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_SLASH_TODO_RE = re.compile(r"^/todos?(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_DEEP_RESEARCH_INTENT_RE = re.compile(
    r"\b((?:do|run|perform|conduct)\s+(?:an?\s+)?(?:extensive|deep|thorough|comprehensive)\s+research|"
    r"(?:extensive|deep|thorough|comprehensive)\s+research\s+(?:on|into|about)|"
    r"research\s+report\s+(?:on|about)|"
    r"gather\s+(?:multiple\s+|diverse\s+)?sources\s+and\s+summarize)\b",
    re.IGNORECASE,
)
_TODO_INTENT_RE = re.compile(
    r"\b(to-?do\s+list|my\s+to-?dos?|add\s+.{1,80}\s+to\s+(?:my\s+|the\s+)?to-?do|"
    r"mark\s+(?:todo|item|task)\s*#?\d+|check\s+off\s+(?:todo|item|task)|"
    r"clear\s+(?:my\s+|the\s+)?to-?do|show\s+(?:my\s+|the\s+)?to-?dos?|"
    r"todo_add|todo_list|todo_update|todo_clear)\b",
    re.IGNORECASE,
)
_COUNCIL_INTENT_RE = re.compile(
    r"\b((?:consult|convene|ask|run|start|summon|use|have|let)\s+(?:the\s+)?cou?ncil|"
    r"llm\s+cou?ncil|cou?ncil\s+(?:meeting|opinion|review|debate|verdict|research|report|essay)|"
    r"multi[- ]model\s+(?:review|debate|cou?ncil|research))\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
_MEDIA_EDITORIAL_URL_RE = re.compile(
    r"https?://(?:editorial\.rottentomatoes\.com|www\.rottentomatoes\.com/guide|"
    r"letterboxd\.com/[^/\s]+/list|myanimelist\.net/topanime)",
    re.IGNORECASE,
)
_MEDIA_DIRECT_CURATOR_RE = re.compile(
    r"\b("
    r"continue\s+watching|watch\s+history|what\s+have\s+i\s+watched|recently\s+watched"
    r"|my\s+list|watchlist|add\s+.{1,60}\s+to\s+my\s+list|remove\s+.{1,60}\s+from\s+my\s+list"
    r"|youtube\s+(?:feed|videos?|channels?)|my\s+youtube|subscribed\s+channels?"
    r")\b",
    re.IGNORECASE,
)
_MEDIA_RECOMMENDATION_RE = re.compile(
    r"\b("
    r"(?:recommend|suggest|give\s+me|find\s+me|list)\s+(?:me\s+)?(?:some\s+|good\s+|great\s+|top\s+|best\s+|a\s+|\d+\s+)?"
    r"(?:[a-z0-9-]+\s+){0,3}(?:movies?|films?|shows?|tv\s+shows?|series|anime)"
    r"|what\s+(?:movie|film|show|series|anime)\s+should\s+i\s+watch"
    r"|(?:movies?|films?|shows?|tv\s+shows?|series|anime)\s+(?:like|similar\s+to)\s+[A-Za-z0-9]"
    r"|(?:movies?|films?|shows?|tv\s+shows?|series|anime)\s+(?:for|to\s+watch|to\s+binge)\b"
    r"|(?:best|top|good|great|essential|must-see)\s+(?:[a-z0-9-]+\s+){0,2}"
    r"(?:movies?|films?|shows?|tv\s+shows?|series|anime)\b"
    r")\b",
    re.IGNORECASE,
)
_ARCHIVE_REF_RE = re.compile(
    r"\b(archived\s+(?:page|pages|article|articles|website|websites|site|content|copy|markdown)|"
    r"(?:from|in|check|use|search)\s+(?:my\s+|the\s+)?(?:local\s+|offline\s+)?archive|"
    r"saved\s+(?:page|pages|article|articles|website|websites)|"
    r"offline\s+(?:archive|copy|markdown|page|pages)|"
    r"cached\s+(?:page|article|copy))\b",
    re.IGNORECASE,
)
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
_CASUAL_DIRECT_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|how'?s\s+it\s+going|what'?s\s+up|"
    r"thanks?|thank\s+you|thx|ok(?:ay)?|cool|nice|got\s+it|great|awesome|"
    r"bye|goodbye|see\s+ya|cheers|say\s+hi|say\s+hello)[\s!?.]*$",
    re.IGNORECASE,
)
_SELF_CONTAINED_TASK_RE = re.compile(
    r"^\s*(?:"
    r"explain\s+(?:python|javascript|typescript|rust|go|java|c\+\+|sql|html|css|regex|git|"
    r"recursion|closures?|decorators?|list\s+comprehensions?|async|promises?|big\s+o|"
    r"object[- ]oriented|functional\s+programming)\b"
    r"|(?:write|draft|compose|create|generate)\s+(?:a\s+|an\s+|me\s+a\s+)?(?:short\s+)?"
    r"(?:poem|haiku|story|email|letter|joke|riddle|essay|script|regex|sql\s+query|"
    r"python|javascript|typescript|bash|function|class|unit\s+test|code)\b"
    r"|(?:rewrite|rephrase|proofread|paraphrase|shorten|polish|format|translate|"
    r"refactor|debug|fix\s+this\s+code|convert\s+this)\b"
    r"|(?:solve|calculate|compute|simplify|evaluate)\s+[\d\s+\-*/^()=xXyY.]+"
    r"|summarize\s+(?:that|this|the\s+above)\b"
    r"|make\s+(?:it|that|this)\s+(?:shorter|longer|simpler|clearer|formal|casual)\b"
    r")",
    re.IGNORECASE,
)
_FACTUAL_OR_LOOKUP_RE = re.compile(
    r"\b("
    r"who\s+(?:is|was|are|founded|created|invented|owns|runs|won|sang|wrote|directed|stars?)\b"
    r"|when\s+(?:did|was|will|is)\b"
    r"|where\s+(?:is|are|can\s+i\s+(?:buy|find|get|visit|watch|stream))\b"
    r"|how(?:'?s|\s+is|\s+are|\s+was|\s+were)\s+(?!you\b|it\s+going\b|your\b)[a-z0-9]"
    r"|what(?:'?s|\s+is|\s+are)\s+(?:the\s+)?(?:specs?|specifications?|price|cost|population|"
    r"capital|release|version|difference|best|top|biggest|largest|fastest|review|reviews|"
    r"lyrics|meaning|cast|plot|summary|score|weather|news|net\s+worth|height|age|"
    r"reception|reaction|reactions|sentiment|verdict|consensus|ratings?|sales|box\s+office|"
    r"deal\s+with|happening\s+with|going\s+on\s+with|status\s+of)\b"
    r"|what\s+(?:are|do)\s+(?:(?:the|most|some|many|hardcore|long-?time|veteran|casual|diehard|"
    r"actual|real)\s+){0,3}(?:people|fans|critics|gamers|players|users|reviewers|audiences?|veterans)\s+"
    r"(?:saying|think|thinking|feeling|complaining|liking|hating)\b"
    r"|how\s+(?:are|is)\s+(?:(?:the|most|some|many|hardcore|long-?time|veteran)\s+){0,2}"
    r"(?:people|fans|critics|gamers|players|users|everyone|audiences?)\s+"
    r"(?:receiving|reacting|responding|feeling|liking|rating|reviewing)\b"
    r"|how\s+(?:is|was|are)\s+.{2,45}\s+(?:received|doing|performing|selling|rated|reviewed)\b"
    r"|is\s+.{2,40}\s+(?:good|bad|worth|out\s+yet|released\s+yet|worth\s+(?:it|buying|playing|watching))\b"
    r"|how\s+(?:does|do)\s+[a-z0-9][a-z0-9._-]{2,}\s+(?:work|compare|perform)\b"
    r"|how\s+much\s+(?:does|is|cost)\b"
    r"|(?:compare|comparison|versus|\bvs\.?\b)\b"
    r"|(?:lyrics|lyric|chords|tabs|tracklist|discography|album|song\s+by|quotes?\s+from|"
    r"cast\s+of|soundtrack|recipe\s+for|ingredients\s+for)\b"
    r"|(?:specs?|specifications?|benchmark|benchmarks|review|reviews|pricing|release\s+date|"
    r"changelog|documentation|docs\s+for|github\s+repo|reception|metacritic|box\s+office|"
    r"controversy|backlash|complaints?|criticisms?|user\s+score|review\s+bomb\w*|"
    r"launch\s+reaction|community\s+sentiment|patch\s+notes|trailer|from\s+all\s+angles)\b"
    r"|(?:best|top)\s+\d+\b"
    r"|(?:best|top)\s+[a-z]+\s+(?:in|near|around|under|for\s+20\d\d)\b"
    r"|tell\s+me\s+about\s+[A-Z0-9]"
    r"|\bby\s+[A-Z][a-zA-Z0-9._-]+"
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
    active_skill_name: str | None = None
    orchestrate: bool = False


def parse_slash_command(text: str) -> tuple[str | None, str]:
    """Parse explicit slash commands (`/search`, `/research`, `/archive`, `/media`, `/council`)."""
    stripped = text.strip()
    match = _SLASH_SEARCH_RE.match(stripped)
    if match:
        return "search", (match.group(1) or "").strip()
    research_match = _SLASH_RESEARCH_RE.match(stripped)
    if research_match:
        return "research", (research_match.group(1) or "").strip()
    arch_match = _SLASH_ARCHIVE_RE.match(stripped)
    if arch_match:
        return "archive", (arch_match.group(1) or "").strip()
    media_match = _SLASH_MEDIA_RE.match(stripped)
    if media_match:
        return "media", (media_match.group(1) or "").strip()
    council_match = _SLASH_COUNCIL_RE.match(stripped)
    if council_match:
        return "council", (council_match.group(1) or "").strip()
    todo_match = _SLASH_TODO_RE.match(stripped)
    if todo_match:
        return "todo", (todo_match.group(1) or "").strip()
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


_CASUAL_FOLLOWUP_SKIP_RE = re.compile(
    r"^(?:thanks?|thank\s+you|thx|ok(?:ay)?|cool|nice|got\s+it|great|awesome|"
    r"summarize\s+that|make\s+it\s+shorter|rewrite\s+(?:that|this)|translate\s+(?:that|this)|"
    r"bye|hi|hello|hey)\b",
    re.IGNORECASE,
)


def route_user_turn(
    user_text: str,
    enabled_tools: list[Tool],
    *,
    enable_proactive_grounding: bool = True,
    has_strong_archive_context: bool = False,
    has_recent_web_research: bool = False,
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
    # Skill tools are selectively activated via slash commands or matching intent,
    # never dumped onto casual chat turns (keeps CPU prompt prefill fast!).
    custom_tools = [
        t for t in enabled_tools if t.source not in (ToolSource.NATIVE, ToolSource.SKILL)
    ]

    text = user_text.strip()

    # 0a. Explicit `/research <topic>` command: activates `research` skill & `deep_research` tool!
    if slash_cmd == "research" and "deep_research" in by_name:
        if not clean_text:
            return RouteDecision(
                mode="direct",
                reason="empty_slash_research",
                effective_user_text=text,
                active_skill_name="research",
            )
        if enable_proactive_grounding and not by_name["deep_research"].requires_approval:
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_research_command",
                selected_tools=[by_name["deep_research"]],
                proactive_calls=[
                    ProactiveCall(
                        tool_name="deep_research",
                        arguments={"topic": clean_text},
                    )
                ],
                effective_user_text=clean_text,
                active_skill_name="research",
            )
        research_tools = [
            by_name[n]
            for n in ("deep_research", "web_search", "fetch_url", "memory_search")
            if n in by_name
        ]
        return RouteDecision(
            mode="tool_loop",
            reason="slash_research_tool_loop",
            selected_tools=[*research_tools, *custom_tools],
            effective_user_text=clean_text,
            active_skill_name="research",
        )

    # 0b. Explicit `/council <topic>` command or explicit council request -> 3-stage local Council!
    if (slash_cmd == "council" or _COUNCIL_INTENT_RE.search(text)) and (
        "consult_council" in by_name
    ):
        council_topic = clean_text if slash_cmd == "council" else text
        council_topic = council_topic or "Give a balanced multi-perspective analysis."
        if enable_proactive_grounding and not by_name["consult_council"].requires_approval:
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_council_command" if slash_cmd == "council" else "council_intent",
                selected_tools=[by_name["consult_council"]],
                proactive_calls=[
                    ProactiveCall(
                        tool_name="consult_council",
                        arguments={"topic": council_topic, "mode": "auto"},
                    )
                ],
                effective_user_text=council_topic,
            )
        return RouteDecision(
            mode="tool_loop",
            reason="council_tool_loop",
            selected_tools=[by_name["consult_council"], *custom_tools],
            effective_user_text=council_topic,
        )

    # 0. Explicit `/media <query>` command: activates the `media-curator` Agent Skill!
    if slash_cmd == "media" and "media_curate" in by_name:
        media_query = clean_text or "recommend what I should watch next based on my history"
        if enable_proactive_grounding and not by_name["media_curate"].requires_approval:
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_media_command",
                selected_tools=[by_name["media_curate"]],
                proactive_calls=[
                    ProactiveCall(
                        tool_name="media_curate",
                        arguments={"query": media_query, "media_type": "auto"},
                    )
                ],
                effective_user_text=media_query,
                active_skill_name="media-curator",
            )
        media_tools = [
            by_name[n]
            for n in ("media_curate", "media_search", "media_mylist", "media_youtube")
            if n in by_name
        ]
        return RouteDecision(
            mode="tool_loop",
            reason="slash_media_tool_loop",
            selected_tools=[*media_tools, *custom_tools],
            effective_user_text=media_query,
            active_skill_name="media-curator",
        )

    # 0a. Explicit `/archive <query>` or `/memory <query>`: instant local Memorilla archive recall!
    if slash_cmd == "archive":
        arch_urls = _extract_urls(clean_text)
        if (
            enable_proactive_grounding
            and arch_urls
            and "fetch_url" in by_name
            and not by_name["fetch_url"].requires_approval
        ):
            focus = _clean_search_query(clean_text, arch_urls)
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_archive_url",
                selected_tools=[by_name["fetch_url"]],
                proactive_calls=[
                    ProactiveCall(
                        tool_name="fetch_url",
                        arguments={
                            "url": arch_urls[0],
                            "question": focus,
                            "follow_links": False,
                            "prefer_archive": True,
                        },
                    )
                ],
                effective_user_text=clean_text,
            )
        if "memory_search" in by_name and not by_name["memory_search"].requires_approval:
            query_arg = clean_text or "archived pages overview"
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_archive_command",
                selected_tools=[by_name["memory_search"]],
                proactive_calls=[
                    ProactiveCall(
                        tool_name="memory_search",
                        arguments={"query": query_arg, "kind": "web_page"},
                    )
                ],
                effective_user_text=query_arg,
            )

    # 0c. Explicit `/todo` command or Todo List intent -> route directly to Todo List Manager!
    todo_tools = [
        by_name[n] for n in ("todo_add", "todo_list", "todo_update", "todo_clear") if n in by_name
    ]
    if (slash_cmd == "todo" or _TODO_INTENT_RE.search(text)) and todo_tools:
        if slash_cmd == "todo" and not clean_text and "todo_list" in by_name:
            return RouteDecision(
                mode="proactive_ground",
                reason="slash_todo_list",
                selected_tools=[by_name["todo_list"]],
                proactive_calls=[ProactiveCall(tool_name="todo_list", arguments={})],
                effective_user_text="Show my current todo list",
            )
        return RouteDecision(
            mode="tool_loop",
            reason="slash_todo_command" if slash_cmd == "todo" else "todo_intent",
            selected_tools=[*todo_tools, *custom_tools],
            effective_user_text=clean_text if slash_cmd == "todo" else text,
            orchestrate=True,
        )

    # 0b. Explicit `/search <query>` command: decomposes multi-angle prompts into focused queries!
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
                sub_queries = decompose_search_queries(clean_text, max_queries=3)
                return RouteDecision(
                    mode="proactive_ground",
                    reason="slash_search_command",
                    selected_tools=[by_name["web_search"]],
                    proactive_calls=[
                        ProactiveCall(
                            tool_name="web_search",
                            arguments={"query": sq, "deep": True},
                        )
                        for sq in sub_queries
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
    mentions_archive = bool(_ARCHIVE_REF_RE.search(text))
    mentions_memory = bool(_MEMORY_SEARCH_RE.search(text)) or mentions_archive
    is_mem_overview = is_memory_overview_query(text)
    explicit_search = bool(_EXPLICIT_SEARCH_RE.search(text))
    is_personal_self = bool(_PERSONAL_SELF_RE.search(text))
    analysis = analyze_query(text)
    needs_web = explicit_search or analysis.needs_fresh or analysis.is_temporal
    is_grounded_followup = (
        has_recent_web_research
        and not is_personal_self
        and not _CASUAL_FOLLOWUP_SKIP_RE.match(text)
        and (
            "?" in text
            or bool(
                re.match(
                    r"^(?:what|how|why|who|when|where|which|are|is|do|does|did|any|"
                    r"tell\s+me|more\s+about|and\s+(?:what|how|why))\b",
                    text,
                    re.IGNORECASE,
                )
            )
        )
    )
    may_benefit_from_search = (
        (not is_personal_self) and bool(_FACTUAL_OR_LOOKUP_RE.search(text))
    ) or is_grounded_followup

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

    # 1c. Organic Media Curator & editorial film-guide routing (when `/media` wasn't typed):
    #     - Editorial URLs, Continue Watching, My List, YouTube feed -> instant proactive_ground
    #     - Movie/TV/anime recommendation requests -> quick no-think orchestrator + `media_curate`
    #       so the model chooses tailored `titles=[...]` and renders poster cards immediately!
    has_media_editorial_url = bool(_MEDIA_EDITORIAL_URL_RE.search(text))
    has_direct_media_curator = bool(_MEDIA_DIRECT_CURATOR_RE.search(text))
    has_media_recommendation = (not urls) and bool(_MEDIA_RECOMMENDATION_RE.search(text))
    if (
        enable_proactive_grounding
        and not custom_tools
        and "media_curate" in by_name
        and not by_name["media_curate"].requires_approval
        and (has_media_editorial_url or has_direct_media_curator or has_media_recommendation)
    ):
        # Explicit add/remove My List goes to tool_loop with compact media_mylist
        if (
            re.search(r"\b(?:add|remove|delete)\b.+\bmy\s+list\b", text, re.IGNORECASE)
            and "media_mylist" in by_name
        ):
            return RouteDecision(
                mode="tool_loop",
                reason="media_mylist_action",
                selected_tools=[by_name["media_mylist"]],
                active_skill_name="media-curator",
            )
        if has_media_editorial_url or has_direct_media_curator:
            return RouteDecision(
                mode="proactive_ground",
                reason=(
                    "media_editorial_guide" if has_media_editorial_url else "media_curator_library"
                ),
                selected_tools=[by_name["media_curate"]],
                proactive_calls=[
                    ProactiveCall(
                        tool_name="media_curate",
                        arguments={"query": text, "media_type": "auto"},
                    )
                ],
                active_skill_name="media-curator",
            )
        # Recommendation prompt (e.g. "Movie for a 25 male to watch alone", "best sci-fi movies"):
        # let the fast no-think orchestrator pick tailored `titles=[...]` and call `media_curate`!
        media_tools = [by_name[n] for n in ("media_curate", "media_search") if n in by_name]
        return RouteDecision(
            mode="tool_loop",
            reason="media_curator_recommendation",
            selected_tools=media_tools,
            active_skill_name="media-curator",
            orchestrate=True,
        )

    # 1d. Explicit extensive/deep research request without `/research` slash command
    if _DEEP_RESEARCH_INTENT_RE.search(text) and "deep_research" in by_name and not custom_tools:
        research_tools = [
            by_name[n]
            for n in ("deep_research", "web_search", "fetch_url", "memory_search")
            if n in by_name
        ]
        return RouteDecision(
            mode="tool_loop",
            reason="deep_research_intent",
            selected_tools=research_tools,
            active_skill_name="research",
        )

    # 2. Explicit pasted URLs or exact UTC time: instant proactive grounding
    if enable_proactive_grounding and not custom_tools:
        if urls and "fetch_url" in by_name and not by_name["fetch_url"].requires_approval:
            focus = _clean_search_query(text, urls)
            proactive_url_calls = [
                ProactiveCall(
                    tool_name="fetch_url",
                    arguments={
                        "url": u,
                        "question": focus,
                        "follow_links": not mentions_archive,
                        "prefer_archive": mentions_archive,
                    },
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
                reason="archived_url_grounding" if mentions_archive else "explicit_url_grounding",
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

    # 2b. Fast self-contained direct chat: ONLY greetings/acks, personal-self questions, or
    # pure self-contained coding/writing/math/translation tasks bypass live web search!
    is_casual_direct = bool(_CASUAL_DIRECT_RE.match(text)) or bool(
        _CASUAL_FOLLOWUP_SKIP_RE.match(text) and len(text.split()) <= 5
    )
    is_self_contained = bool(_SELF_CONTAINED_TASK_RE.match(text)) and not needs_web and not urls
    if (
        (is_casual_direct or is_self_contained or is_personal_self)
        and not needs_web
        and not urls
        and not mentions_time
        and not custom_tools
    ):
        return RouteDecision(mode="direct", reason="direct_chat_no_tools_needed")

    # 3. Normal Model-Driven Tool Loop (no Research Agent overhead):
    # Equip the model with its compact native toolkit (`web_search`, `fetch_url`,
    # `memory_search`, `current_time`, plus custom tools) so its own reasoning decides
    # whether any tool is needed and crafts exact search queries via native tool calling.
    if (
        urls
        or needs_web
        or may_benefit_from_search
        or mentions_time
        or custom_tools
        or "web_search" in by_name
    ):
        selected_tools: list[Tool] = list(custom_tools)
        if "web_search" in by_name and (
            needs_web or may_benefit_from_search or (not urls and not mentions_time)
        ):
            selected_tools.append(by_name["web_search"])
        if "fetch_url" in by_name and (urls or any(t.name == "web_search" for t in selected_tools)):
            selected_tools.append(by_name["fetch_url"])
        if "memory_search" in by_name and not urls and not custom_tools:
            selected_tools.append(by_name["memory_search"])
        if mentions_time and "current_time" in by_name:
            selected_tools.append(by_name["current_time"])
        if selected_tools:
            reason = (
                f"model_driven_web_search ({analysis.fresh_reason or 'search'})"
                if needs_web
                else (
                    "model_driven_factual_search"
                    if may_benefit_from_search
                    else ("preselected_tools" if custom_tools else "model_driven_tool_loop")
                )
            )
            return RouteDecision(
                mode="tool_loop",
                reason=reason,
                selected_tools=selected_tools,
                orchestrate=bool(enable_proactive_grounding and not custom_tools),
            )

    # 4. Fallback when web_search is disabled/unavailable
    if has_strong_archive_context and not urls and not mentions_time and not custom_tools:
        return RouteDecision(mode="direct", reason="memorilla_archive_context_direct")
    return RouteDecision(mode="direct", reason="direct_chat_no_tools_needed")
