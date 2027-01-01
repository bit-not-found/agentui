"""Multi-Angle Autonomous Research Council Agent (Model-First, KV-Cache Warm).

Architecture:
- Runs 3 Council Researchers STRICTLY ONE AT A TIME (sequentially on the user's selected
  dropdown model by default for zero CPU weight swaps, or across up to 3 local models when
  explicitly requested via `mode="models"` / `models=...`).
- Each Council Researcher runs its OWN model-first autonomous agent loop:
  - Reads the user's raw question FIRST (lean ~250-token Step 1 prompt -> fast CPU prefill,
    no blind pre-search dump before the model thinks).
  - Keeps `member_messages` append-only (never mutating earlier messages!) so Ollama's KV
    prefix cache hits 100% across Steps 2..N and final findings synthesis.
  - Attacks a distinct research angle, calls `council_web_search`, `council_fetch_url`, and
    `council_read_archive`, questions its own results, and runs multiple different queries
    until facts are corroborated across independent sources.
  - Uses its own isolated MEMORILLA latent memory & private Markdown archive
    (`CouncilMemberMemory`) so Council searches NEVER pollute the user's normal archive.
  - Outputs clean, scannable Markdown findings (NOT an academic essay) with numbered inline
    citations `[1]`, `[2]` and NO trailing reference list.
- After all 3 researchers finish, runs a concise Peer Cross-Check Audit (`council_peer_review`),
  remaps all inline citations to the exact global Unified Verified Sources `[1]..[N]`, and
  hands the compact dossier to the Final Chairperson for clean normal-format synthesis.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from core.agent.events import RunEvent
from core.agent.harvard import (
    HarvardSource,
    build_harvard_source,
    classify_reputability,
    disambiguate_harvard_sources,
    format_accessed_date,
    rank_sources_by_corroboration,
)
from core.agent.resources import build_model_runtime_profile
from core.config import Settings
from core.llm.adapter import (
    ModelCapabilities,
    ParsedToolCall,
    build_chat_payload,
    parse_chat_chunk,
)
from core.llm.models import ModelManager
from core.llm.ollama import OllamaClient, OllamaError
from core.memory.council_memory import CouncilMemberMemory, CouncilMemberMemoryPool
from core.rag.crawler import WebCrawler
from core.rag.extractor import ExtractedPage, normalize_domain
from core.rag.query_analyzer import (
    DateTimeContext,
    assess_search_sufficiency,
    build_adjusted_search_query,
    decompose_search_queries,
    extract_core_query_terms,
    find_missing_query_terms,
    get_datetime_context,
)
from core.rag.search import SearchHit, WebSearchClient, is_non_text_media_url
from core.schemas import RunOptions

logger = logging.getLogger(__name__)

_EMBED_MODEL_RE = re.compile(r"(?:embed|bge-|e5-|snowflake-arctic-embed|minilm)", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)
_TOPIC_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)


def extract_question_pieces(
    topic: str,
    *,
    dt: DateTimeContext,
    seat_angle: str = "",
    max_pieces: int = 3,
) -> list[str]:
    """Break a user's topic into EVERY distinct piece/sub-question for Phase 1 grounding.

    Ensures each Council Member first acquires foundational, up-to-date knowledge on every
    piece of what the user asked (multi-question splits, comparisons, multi-clause topics,
    plus the member's specialized angle) BEFORE entering its own deep verification loop.
    """
    no_urls = _TOPIC_URL_RE.sub(" ", topic).strip()
    cleaned = " ".join(no_urls.split()).strip()
    if not cleaned:
        return []

    raw_clauses: list[str] = []
    # 1. Explicit multi-question / bullet / newline / semicolon splits
    segments = re.split(r"(?:\?+|;|\n+|(?:^|\s)\d+[.)]\s+)", no_urls)
    for seg in segments:
        s = " ".join(seg.split()).strip(" -•*,.:")
        if len(s) >= 4 and len(s.split()) >= 2:
            raw_clauses.append(s)

    candidates: list[str] = []
    if len(raw_clauses) >= 2:
        # Preserve EVERY distinct sub-question first (1 dedicated slot per clause before
        # any secondary expansion) so multi-part user prompts never drop later questions.
        lead_terms = extract_core_query_terms(raw_clauses[0])[:2]
        lead_anchor = " ".join(lead_terms)
        for idx, clause in enumerate(raw_clauses[:max_pieces]):
            clause_q = decompose_search_queries(clause, dt=dt, max_queries=1)[0]
            # If a follow-up clause omits the main subject from clause 1 (e.g. "How does the
            # story compare to RDR2?" after "How is GTA 6 selling?"), anchor it cleanly.
            if idx > 0 and lead_terms:
                clause_low = clause_q.lower()
                if not any(t in clause_low for t in lead_terms):
                    clause_q = f"{lead_anchor} {clause_q}"
            candidates.append(clause_q)
        # If there are still unused slots, add secondary angle expansions
        if len(candidates) < max_pieces:
            for clause in raw_clauses[:max_pieces]:
                extra_qs = decompose_search_queries(clause, dt=dt, max_queries=2)
                for eq in extra_qs[1:]:
                    candidates.append(eq)
    else:
        # Decompose single complex/comparative/multi-angle topic into focused sub-queries
        candidates.extend(decompose_search_queries(cleaned, dt=dt, max_queries=max_pieces))

    # Add this seat's distinct investigative angle so the 3 members cover complementary terrain
    if seat_angle.strip():
        core_terms = extract_core_query_terms(cleaned)[:5]
        anchor = " ".join(core_terms) if core_terms else cleaned[:55]
        angle_q = " ".join(f"{anchor} {seat_angle} {dt.year}".split()[:9])
        candidates.append(angle_q)

    deduped: list[str] = []
    seen: set[str] = set()
    for q in candidates:
        compact = " ".join(q.split()[:10]).strip()
        norm = compact.lower()
        if compact and norm not in seen:
            seen.add(norm)
            deduped.append(compact)
        if len(deduped) >= max_pieces:
            break
    return deduped or [cleaned[:90]]


_SEAT_ROLES: tuple[tuple[str, str, str], ...] = (
    (
        "Primary Fact Researcher",
        "Establish core facts, current numbers, dates, official announcements, and direct answers "
        "to every part of the user's question from independent live sources.",
        "official facts data latest update",
    ),
    (
        "Critical Verification Analyst",
        "Question initial or mainstream claims, search for counter-evidence, user/community "
        "complaints, flaws, caveats, and overlooked details using different queries.",
        "criticism issues complaints counterarguments",
    ),
    (
        "Context & Consensus Researcher",
        "Investigate comparisons, broader context, real-world reception, expert consensus, "
        "and the very latest developments across multiple independent sources.",
        "comparisons consensus latest developments",
    ),
)

_REFERENCES_TAIL_RE = re.compile(
    r"\n{1,3}(?:#{1,4}\s*(?:References|Bibliography|Sources|Citations)\b|\*\*(?:References|Bibliography)\*\*)[\s\S]*$",
    re.IGNORECASE,
)
_INLINE_NUM_CITE_RE = re.compile(r"\[(\d{1,3})\]")
_PLANNED_SEARCH_RE = re.compile(
    r"(?:search(?:\s+for)?|query|look\s+up)\s*[:\-]?\s*[\"']([^\"'\n]{4,90})[\"']",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CouncilMemberSpec:
    seat_index: int
    role_name: str
    label: str
    model: str
    memory_key: str
    role_focus: str
    angle_suffix: str


@dataclass
class CouncilMemberOutcome:
    spec: CouncilMemberSpec
    report_text: str
    sources: list[HarvardSource] = field(default_factory=list)
    local_num_to_url: dict[int, str] = field(default_factory=dict)
    queries_run: list[str] = field(default_factory=list)
    archive_reads: int = 0
    steps_taken: int = 0
    duration_ms: int = 0
    error: str | None = None


@dataclass
class CouncilSessionResult:
    topic: str
    members: list[CouncilMemberOutcome]
    master_sources: list[HarvardSource]
    peer_review_text: str
    consensus_order: list[tuple[str, float]]
    dossier_for_chairperson: str


def strip_inline_think(text: str) -> str:
    """Remove any literal `<think>...</think>` blocks from member output."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def strip_references_section(text: str) -> str:
    """Strip any trailing `## References` / `### References` section to keep answers clean."""
    return _REFERENCES_TAIL_RE.sub("", text).strip()


def remap_member_citations(
    text: str,
    local_num_to_url: dict[int, str],
    global_url_to_num: dict[str, int],
) -> str:
    """Remap per-member inline `[k]` citations to global Unified Verified Source `[N]` indices."""
    if not text or not local_num_to_url or not global_url_to_num:
        return text

    def _replace(match: re.Match[str]) -> str:
        local_idx = int(match.group(1))
        url = local_num_to_url.get(local_idx)
        if not url:
            return match.group(0)
        global_idx = global_url_to_num.get(url.rstrip("/"))
        return f"[{global_idx}]" if global_idx is not None else ""

    return _INLINE_NUM_CITE_RE.sub(_replace, text)


def _extract_planned_search_query(
    *,
    text: str,
    thinking: str,
    topic: str,
    seat_angle: str,
    prior_queries: list[str],
    dt: DateTimeContext,
) -> str:
    """Extract a search query the model itself intended when it forgot to emit a tool call."""
    prior_low = {q.lower() for q in prior_queries}
    for blob in (text, thinking):
        if not blob:
            continue
        for m in _PLANNED_SEARCH_RE.finditer(blob):
            cand = " ".join(m.group(1).split()[:10]).strip()
            if len(cand) >= 4 and cand.lower() not in prior_low:
                return cand
    pieces = extract_question_pieces(topic, dt=dt, seat_angle=seat_angle, max_pieces=2)
    for p in pieces:
        if p.lower() not in prior_low:
            return p
    return build_adjusted_search_query(
        f"{topic} {seat_angle}",
        dt=dt,
        prior_queries=prior_queries,
        attempt=len(prior_queries) + 1,
    )


def parse_ranking_from_text(ranking_text: str) -> list[str]:
    """Extract ordered `Report A/B/C` or `Response A/B/C` rankings from peer review text."""
    section = ranking_text
    if "FINAL RANKING:" in ranking_text.upper():
        parts = re.split(r"FINAL RANKING:", ranking_text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) >= 2:
            section = parts[1]

    numbered = re.findall(r"\d+\.\s*((?:Response|Report)\s+[A-Z])\b", section, flags=re.IGNORECASE)
    if numbered:
        return [f"Response {m.split()[-1].upper()}" for m in numbered]

    matches = re.findall(r"\b(?:Response|Report)\s+([A-Z])\b", section, flags=re.IGNORECASE)
    seen: list[str] = []
    for letter in matches:
        label = f"Response {letter.upper()}"
        if label not in seen:
            seen.append(label)
    return seen


def compute_consensus_order(
    labels: list[str],
    rankings: list[list[str]],
) -> list[tuple[str, float]]:
    """Aggregate peer rankings using Borda count (higher score = stronger consensus)."""
    scores: dict[str, float] = {label: 0.0 for label in labels}
    n = len(labels)
    for rank_list in rankings:
        seen: set[str] = set()
        pos = 0
        for item in rank_list:
            if item in scores and item not in seen:
                scores[item] += float(max(n - pos, 1))
                seen.add(item)
                pos += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _extract_inline_tool_calls(
    text: str, *, allowed_names: set[str]
) -> tuple[list[ParsedToolCall], str]:
    """Recover inline `<tool_call>{...}</tool_call>` JSON blocks if emitted in text."""
    calls: list[ParsedToolCall] = []
    for match in _INLINE_TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or obj.get("tool") or "").strip()
        args = obj.get("arguments") or obj.get("args") or {}
        if name in allowed_names and isinstance(args, dict):
            calls.append(
                ParsedToolCall(
                    id=f"c_inline_{uuid.uuid4().hex[:8]}",
                    name=name,
                    arguments=args,
                )
            )
    cleaned = _INLINE_TOOL_CALL_RE.sub("", text).strip()
    return calls, cleaned


def _council_member_tool_schemas() -> list[dict[str, Any]]:
    """Ultra-compact Ollama function-calling schemas (~140 tok total) for fast CPU prefill."""
    return [
        {
            "type": "function",
            "function": {
                "name": "council_web_search",
                "description": (
                    "Live web search into your private Council archive; returns numbered "
                    "grounded passages [1], [2] and URLs."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Focused 3-8 word keywords."}
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "council_fetch_url",
                "description": (
                    "Fetch a full webpage into your private Council archive to inspect details."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string", "description": "Full https:// URL."}},
                    "required": ["url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "council_read_archive",
                "description": (
                    "Read a full archived source from your private Council Memorilla archive."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_or_url": {
                            "type": "string",
                            "description": "URL or topic to read from your private archive.",
                        }
                    },
                    "required": ["query_or_url"],
                },
            },
        },
    ]


async def resolve_council_members(
    *,
    model_manager: ModelManager,
    settings: Settings,
    active_model: str,
    models_arg: str = "",
    mode: Literal["auto", "perspectives", "models"] = "auto",
) -> list[CouncilMemberSpec]:
    """Select 3 sequential Council Members using the active dropdown model by default.

    - Default (`mode="auto"` with no explicit `models` override): runs ALL 3 deep-research
      Council Members sequentially on `active_model` (the model selected in the dropdown!),
      keeping weights 100% warm in RAM with zero CPU reload penalties while giving each seat
      its own isolated context, isolated MEMORILLA archive, and investigative role.
    - Multi-model (`mode="models"` OR explicit `models="a,b,c"` / `models="all"` /
      `CORE_COUNCIL_MODELS`): switches sequentially across up to 3 installed local models.
    """
    target_seats = max(1, min(settings.council_max_models, 3))
    configured_raw = (models_arg or settings.council_models or "").strip()
    base_model = active_model or settings.default_model
    use_multi_models = mode == "models" or (mode == "auto" and bool(configured_raw))

    chosen_models: list[str] = []
    if use_multi_models:
        try:
            installed_infos = await model_manager.list_models()
        except Exception:
            installed_infos = []
        installed_chat = [
            m.name for m in installed_infos if m.name and not _EMBED_MODEL_RE.search(m.name)
        ]
        lower_map = {m.lower(): m for m in installed_chat}

        if configured_raw and configured_raw.lower() != "all":
            for raw_name in configured_raw.split(","):
                name = raw_name.strip()
                if not name:
                    continue
                canonical = lower_map.get(name.lower(), name)
                if canonical not in chosen_models:
                    chosen_models.append(canonical)
                if len(chosen_models) >= target_seats:
                    break
        else:
            if base_model and base_model.lower() in lower_map:
                chosen_models.append(lower_map[base_model.lower()])
            for m in installed_chat:
                if m not in chosen_models:
                    chosen_models.append(m)
                if len(chosen_models) >= target_seats:
                    break

    if not chosen_models:
        chosen_models = [base_model]

    specs: list[CouncilMemberSpec] = []
    for idx in range(target_seats):
        role_name, role_focus, angle_suffix = _SEAT_ROLES[idx % len(_SEAT_ROLES)]
        model_name = chosen_models[idx % len(chosen_models)]
        short_model = model_name.split("/")[-1]
        label = (
            f"{short_model} · {role_name}"
            if len(chosen_models) >= 2
            else f"{role_name} ({short_model})"
        )
        mem_key = f"seat{idx + 1}_{model_name}"
        specs.append(
            CouncilMemberSpec(
                seat_index=idx + 1,
                role_name=role_name,
                label=label,
                model=model_name,
                memory_key=mem_key,
                role_focus=role_focus,
                angle_suffix=angle_suffix,
            )
        )
    return specs


class DeepCouncilRunner:
    """Orchestrates sequential 3-model deep-research Council Members + Peer Review."""

    def __init__(
        self,
        *,
        settings: Settings,
        ollama: OllamaClient,
        model_manager: ModelManager,
        search_client: WebSearchClient,
        crawler: WebCrawler,
        memory_pool: CouncilMemberMemoryPool,
    ) -> None:
        self._settings = settings
        self._ollama = ollama
        self._model_manager = model_manager
        self._search_client = search_client
        self._crawler = crawler
        self._memory_pool = memory_pool

    async def _stream_member_llm(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        caps: ModelCapabilities,
        num_ctx: int,
        think_override: bool | None,
        max_tokens: int,
        temperature: float,
        first_token_timeout_s: float,
        chunk_timeout_s: float = 45.0,
        emit: Callable[[RunEvent], Awaitable[None]] | None = None,
        status_id: str | None = None,
        heartbeat_label: str = "Thinking on CPU",
        emit_thinking: bool = False,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> tuple[str, str, list[ParsedToolCall], str | None]:
        """Run one Ollama streaming call with live CPU heartbeats + first-token/chunk watchdogs.

        Mirrors our fast normal agent loop: never hangs silently for 180s and never kills
        an actively streaming academic essay mid-sentence!
        """
        eff_think: bool | None = None
        if caps.supports_thinking:
            eff_think = think_override is not False

        payload = build_chat_payload(
            model=model,
            messages=messages,
            tools=tools if (tools and caps.supports_tools) else None,
            options=RunOptions(
                temperature=temperature,
                num_predict=max_tokens,
                num_ctx=num_ctx,
                keep_alive=self._settings.default_keep_alive,
            ),
            default_num_ctx=num_ctx,
            default_keep_alive=self._settings.default_keep_alive,
            think=eff_think,
            caps=caps,
            stream=True,
        )

        text_chunks: list[str] = []
        think_chunks: list[str] = []
        collected_calls: list[ParsedToolCall] = []
        seen_call_ids: set[str] = set()
        got_first = False
        in_inline_think = False
        started_at = time.monotonic()

        hb_stop = asyncio.Event()
        hb_task: asyncio.Task[None] | None = None
        if emit is not None and status_id:

            async def _hb_loop() -> None:
                interval = max(1.0, self._settings.llm_heartbeat_interval_seconds)
                while not hb_stop.is_set():
                    try:
                        await asyncio.wait_for(hb_stop.wait(), timeout=interval)
                        break
                    except TimeoutError:
                        elapsed = int(time.monotonic() - started_at)
                        await emit(
                            RunEvent.tool_status(
                                id=status_id,
                                description=f"{heartbeat_label} ({elapsed}s)…",
                                done=False,
                            )
                        )

            hb_task = asyncio.create_task(_hb_loop())

        stream_gen = self._ollama.chat_stream(payload)
        stream_iter = stream_gen.__aiter__()
        try:
            while True:
                wait_s = chunk_timeout_s if got_first else first_token_timeout_s
                try:
                    raw_chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=wait_s)
                except StopAsyncIteration:
                    break
                if not got_first:
                    got_first = True
                    hb_stop.set()
                parsed = parse_chat_chunk(raw_chunk)
                if parsed.error:
                    return "", "", [], parsed.error
                if parsed.thinking_delta:
                    think_chunks.append(parsed.thinking_delta)
                    if emit_thinking and emit is not None:
                        await emit(RunEvent.thinking_delta(parsed.thinking_delta))
                if parsed.text_delta:
                    piece = parsed.text_delta
                    text_chunks.append(piece)
                    lower_p = piece.lower()
                    if "<think>" in lower_p:
                        in_inline_think = True
                    if in_inline_think:
                        if "</think>" in lower_p:
                            in_inline_think = False
                    elif on_text_delta is not None:
                        await on_text_delta(piece)
                for tc in parsed.tool_calls:
                    if tc.id not in seen_call_ids:
                        seen_call_ids.add(tc.id)
                        collected_calls.append(tc)
        except TimeoutError:
            phase = "streaming" if got_first else "prompt prefill"
            partial = strip_inline_think("".join(text_chunks))
            return (
                partial,
                "".join(think_chunks).strip(),
                collected_calls,
                f"stalled during {phase} ({wait_s:.0f}s)",
            )
        except (OllamaError, Exception) as exc:
            return "", "", [], f"{type(exc).__name__}: {exc}"
        finally:
            hb_stop.set()
            if hb_task is not None:
                hb_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await hb_task
            await stream_gen.aclose()

        raw_text = "".join(text_chunks)
        clean_text = strip_inline_think(raw_text)
        if not collected_calls and tools and "<tool_call>" in clean_text:
            allowed = {t["function"]["name"] for t in tools}
            inline_calls, clean_text = _extract_inline_tool_calls(clean_text, allowed_names=allowed)
            collected_calls.extend(inline_calls)
        return clean_text, "".join(think_chunks).strip(), collected_calls, None

    async def _member_web_search(
        self,
        *,
        query: str,
        deep: bool,
        member_mem: CouncilMemberMemory,
        source_registry: dict[str, HarvardSource],
        evidence_store: dict[str, tuple[HarvardSource, str]],
        url_to_local_num: dict[str, int],
        accessed_date: str,
        safesearch: int,
        emit_note: Callable[[str], Awaitable[None]],
        url_hit_counts: dict[str, int] | None = None,
        discovered_urls: list[tuple[str, str]] | None = None,
    ) -> str:
        """Execute multi-source factual web search into THIS member's private Council archive.

        Ranks candidate URLs by topical relevance + search consensus + cross-search recurrence
        + balanced source-quality tiebreaker (never blindly elevating scholar-only domains).
        Returns numbered inline-citable `[1]`, `[2]` passages + URLs for deeper fetching.
        """
        dt = get_datetime_context(self._settings.timezone)
        cleaned_query = " ".join(query.split()).strip()
        if not cleaned_query:
            return "Error: empty search query."

        def _assign_num(norm_u: str) -> int:
            if norm_u not in url_to_local_num:
                url_to_local_num[norm_u] = len(url_to_local_num) + 1
            return url_to_local_num[norm_u]

        query_terms = extract_core_query_terms(cleaned_query)
        tried_queries: list[str] = [cleaned_query]
        all_hits: list[SearchHit] = []
        crawled_pages: list[ExtractedPage] = []
        visited_urls: set[str] = set()
        indexed_urls: list[str] = []

        async def _search_and_crawl(q: str, max_crawl: int) -> None:
            hits = await self._search_client.search(
                q,
                max_results=max(self._settings.web_search_max_results, 8),
                safesearch=safesearch,
            )
            if not hits:
                return
            await member_mem.rag_store.index_search_snippets(hits)

            # Score hits by topical match + search engine rank + multi-search recurrence
            # + mild quality tiebreaker (balances factual consensus over scholar-only bias!)
            scored_hits: list[tuple[float, SearchHit]] = []
            for rank_idx, h in enumerate(hits):
                u_norm = h.url.rstrip("/")
                if url_hit_counts is not None:
                    url_hit_counts[u_norm] = url_hit_counts.get(u_norm, 0) + 1
                if (
                    discovered_urls is not None
                    and not is_non_text_media_url(h.url)
                    and all(u != h.url for u, _t in discovered_urls)
                ):
                    discovered_urls.append((h.url, (h.title or normalize_domain(h.url))[:80]))
                dom = normalize_domain(h.url)
                _tier, quality_tie = classify_reputability(dom)
                hay = f"{h.title} {h.snippet}".lower()
                rel = (
                    sum(1 for t in query_terms if t in hay) / max(len(query_terms), 1)
                    if query_terms
                    else 0.5
                )
                rank_bonus = max(0.0, 0.45 - rank_idx * 0.05)
                recur = (
                    min(0.4, max(0, url_hit_counts.get(u_norm, 1) - 1) * 0.2)
                    if url_hit_counts is not None
                    else 0.0
                )
                scored_hits.append((rel * 1.4 + rank_bonus + recur + quality_tie, h))
            scored_hits.sort(key=lambda x: x[0], reverse=True)

            to_crawl: list[str] = []
            seen_doms = {p.domain for p in crawled_pages}
            for _bonus, h in scored_hits:
                all_hits.append(h)
                if h.url not in indexed_urls:
                    indexed_urls.append(h.url)
                u_norm = h.url.rstrip("/")
                if u_norm in visited_urls or is_non_text_media_url(h.url):
                    continue
                dom = normalize_domain(h.url)
                if len(to_crawl) < max_crawl and (dom not in seen_doms or len(to_crawl) < 2):
                    visited_urls.add(u_norm)
                    seen_doms.add(dom)
                    to_crawl.append(h.url)

            if to_crawl:
                outcomes = await self._crawler.crawl_urls_detailed(to_crawl)
                for out in outcomes:
                    if out.ok and out.page is not None:
                        await member_mem.archive_page(out.page)
                        crawled_pages.append(out.page)
                        if out.page.url not in indexed_urls:
                            indexed_urls.append(out.page.url)

        await _search_and_crawl(cleaned_query, max_crawl=4 if deep else 2)

        passages = await member_mem.rag_store.retrieve(
            cleaned_query,
            candidate_urls=indexed_urls or None,
            top_k=5,
            max_per_domain=2,
            max_chars=4200,
            prefer_fresh=True,
        )

        # Adaptive query adjustment if thin, single-source, or low topical relevance!
        for attempt in range(1, (2 if deep else 1) + 1):
            needs_retry, reason = assess_search_sufficiency(passages, query=cleaned_query)
            if not needs_retry:
                break
            _cov, missing_terms = find_missing_query_terms(passages, query=cleaned_query)
            adj_q = build_adjusted_search_query(
                cleaned_query,
                dt=dt,
                prior_queries=tried_queries,
                attempt=attempt,
                missing_terms=missing_terms,
            )
            if adj_q.lower() in {q.lower() for q in tried_queries}:
                break
            tried_queries.append(adj_q)
            await emit_note(f"  ↻ Refining query ({reason}) → `{adj_q}`\n")
            await _search_and_crawl(adj_q, max_crawl=3)
            passages = await member_mem.rag_store.retrieve(
                " ".join(tried_queries),
                candidate_urls=indexed_urls or None,
                top_k=5,
                max_per_domain=2,
                max_chars=4500,
                prefer_fresh=True,
            )

        if not passages:
            # Offline/empty fallback to THIS member's own private Memorilla archive!
            arch_hits = await member_mem.memory_store.recall(
                cleaned_query,
                kinds=["web_page", "note"],
                top_k=4,
                max_chars=2600,
                min_score=0.14,
            )
            if not arch_hits:
                return (
                    f"No live or archived sources found for query: '{cleaned_query}'. "
                    "Try a different, sharper keyword query."
                )
            lines = [f"Private archive hits for '{cleaned_query}' (verify recency):"]
            for h in arch_hits:
                src = build_harvard_source(
                    url=h.source_ref or f"council://{member_mem.slug}",
                    title=h.title,
                    accessed_date=accessed_date,
                    fallback_year=dt.year,
                )
                norm_u = src.url.rstrip("/")
                source_registry.setdefault(norm_u, src)
                evidence_store[norm_u] = (source_registry[norm_u], h.content[:900])
                num = _assign_num(norm_u)
                lines.append(
                    f"[{num}] {src.author_or_org} ({src.year}) — {src.title}\n"
                    f"URL: {src.url}\n{h.content[:550]}"
                )
            return "\n\n".join(lines)

        # Register every retrieved source & assign deterministic numbered inline IDs [1], [2]...
        for p in passages:
            norm_u = p.url.rstrip("/")
            if norm_u not in source_registry:
                source_registry[norm_u] = build_harvard_source(
                    url=p.url,
                    title=p.title or p.domain,
                    published_at=p.published_at,
                    accessed_date=accessed_date,
                    fallback_year=dt.year,
                )
        disambiguated = disambiguate_harvard_sources(list(source_registry.values()))
        for s in disambiguated:
            source_registry[s.url.rstrip("/")] = s

        blocks: list[str] = [
            f"Search results for '{cleaned_query}' (cite inline as [N]; fetch full page via "
            "council_fetch_url if you need deeper details):"
        ]
        for p in passages:
            norm_u = p.url.rstrip("/")
            hs = source_registry[norm_u]
            num = _assign_num(norm_u)
            prev_ev = evidence_store.get(norm_u)
            if prev_ev is None or len(p.content) > len(prev_ev[1]):
                evidence_store[norm_u] = (hs, p.content[:1200])
            heading_part = f" — {p.heading}" if p.heading else ""
            blocks.append(
                f"[{num}] {hs.author_or_org} ({hs.year}{hs.suffix}) · {hs.title}{heading_part}\n"
                f"URL: {hs.url}\n{p.content[:650]}"
            )
        return "\n\n".join(blocks)

    async def _member_fetch_url(
        self,
        *,
        url: str,
        focus: str,
        member_mem: CouncilMemberMemory,
        source_registry: dict[str, HarvardSource],
        evidence_store: dict[str, tuple[HarvardSource, str]],
        url_to_local_num: dict[str, int],
        accessed_date: str,
    ) -> str:
        """Fetch full webpage into THIS member's private archive and return `[N]`-tagged text."""
        clean_url = url.strip()
        if not clean_url.startswith(("http://", "https://")):
            return "Error: URL must start with http:// or https://."

        def _assign_num(norm_u: str) -> int:
            if norm_u not in url_to_local_num:
                url_to_local_num[norm_u] = len(url_to_local_num) + 1
            return url_to_local_num[norm_u]

        dt = get_datetime_context(self._settings.timezone)
        outcomes = await self._crawler.crawl_urls_detailed([clean_url])
        if not outcomes or not outcomes[0].ok or outcomes[0].page is None:
            reason = outcomes[0].error_reason if outcomes else "fetch failed"
            cached = await member_mem.read_full_archived_source(clean_url, max_chars=4500)
            if cached:
                hs = build_harvard_source(
                    url=clean_url,
                    title=cached["title"],
                    accessed_date=accessed_date,
                    fallback_year=dt.year,
                )
                norm_u = clean_url.rstrip("/")
                source_registry[norm_u] = hs
                evidence_store[norm_u] = (hs, cached["content"][:1600])
                num = _assign_num(norm_u)
                return (
                    f"[{num}] {hs.author_or_org} ({hs.year}) · {hs.title} "
                    f"(cached; live fetch failed: {reason})\nURL: {hs.url}\n\n"
                    f"{cached['content'][:2800]}"
                )
            return f"Could not fetch {clean_url}: {reason}"

        page = outcomes[0].page
        await member_mem.archive_page(page)
        hs = build_harvard_source(
            url=page.url,
            title=page.title or page.domain,
            published_at=page.published_at,
            accessed_date=accessed_date,
            fallback_year=dt.year,
        )
        norm_u = page.url.rstrip("/")
        source_registry[norm_u] = hs
        disambiguated = disambiguate_harvard_sources(list(source_registry.values()))
        for s in disambiguated:
            source_registry[s.url.rstrip("/")] = s
        hs = source_registry[norm_u]
        num = _assign_num(norm_u)

        body = page.text[:4200].strip()
        evidence_store[norm_u] = (hs, body[:1600])
        focus_note = f" (focus: {focus})" if focus else ""
        return (
            f"[{num}] {hs.author_or_org} ({hs.year}{hs.suffix}) · {hs.title}{focus_note}\n"
            f"URL: {hs.url}\nArchived privately in your Council archive.\n\n{body}"
        )

    async def _run_single_member(
        self,
        *,
        spec: CouncilMemberSpec,
        total_members: int,
        topic: str,
        num_ctx: int,
        think_override: bool | None,
        incognito: bool,
        accessed_date: str,
        emit: Callable[[RunEvent], Awaitable[None]],
    ) -> CouncilMemberOutcome:
        """Run one Council Researcher's model-first, KV-cache-warm autonomous research loop.

        Flow:
        1. Step 1 is ULTRA-LEAN (~250 tok) and MODEL-FIRST: the model reads the raw topic
           first, plans its angle, and invokes `council_web_search` / `council_fetch_url`.
        2. `member_messages` is strictly append-only (never mutating earlier messages!) so
           Ollama's KV prefix cache hits 100% across Steps 2..N and final synthesis.
        3. Smart harness assist: if the model talks without calling a tool on Step 1, we
           execute its intended search and feed results back; if it tries to stop after only
           1 search, we nudge it in-thread to question its findings and run different queries.
        4. Output is clean, scannable Markdown with inline `[1]`, `[2]` citations and NO
           academic essay boilerplate or trailing reference list.
        """
        t0 = time.monotonic()
        stage_key = f"council_member_{spec.seat_index}"
        stage_title = f"Council Researcher {spec.seat_index}/{total_members} · {spec.label}"
        safesearch = 0 if incognito else 1
        dt = get_datetime_context(self._settings.timezone)

        async def _emit_stage(text: str, *, done: bool = False) -> None:
            await emit(
                RunEvent.agent_stage(
                    stage=stage_key,
                    title=stage_title,
                    text=text,
                    done=done,
                )
            )

        await _emit_stage(
            f"Model: {spec.model} | Angle: {spec.role_name}\n"
            f"Isolated MEMORILLA archive active ({spec.memory_key}).\n",
            done=False,
        )

        member_mem = await self._memory_pool.get_member_memory(spec.memory_key, incognito=incognito)
        source_registry: dict[str, HarvardSource] = {}
        evidence_store: dict[str, tuple[HarvardSource, str]] = {}
        url_to_local_num: dict[str, int] = {}
        url_hit_counts: dict[str, int] = {}
        discovered_urls: list[tuple[str, str]] = []
        queries_run: list[str] = []
        member_todos: list[dict[str, Any]] = []
        archive_reads = 0
        steps_taken = 0
        tool_actions = 0

        try:
            caps = await self._model_manager.get_capabilities(spec.model)
            is_large_cpu_model = caps.parameter_size_b is not None and caps.parameter_size_b >= 3.0
            pasted_urls = [u.rstrip(".,;:!?") for u in _TOPIC_URL_RE.findall(topic)][:2]

            # Compact 1-line pointer ONLY if this member already has relevant private memory
            prior_mem_hint = ""
            try:
                readout = await member_mem.memory_store.read_memory_slots(
                    topic, max_tokens=90, slot_count=1
                )
                if readout.formatted_block:
                    snippet_1 = " ".join(readout.formatted_block.split())[:220]
                    prior_mem_hint = (
                        f"\nPrivate archive hint (re-verify live): {snippet_1} "
                        "(use `council_read_archive` to inspect full page)."
                    )
            except Exception:
                pass

            # Lean SuperQwen Council Researcher system prompt (~145 tokens for fast Step 1 prefill)
            research_system = (
                f"You are SuperQwen Council Researcher {spec.seat_index}/{total_members}: "
                f"{spec.role_name}. Today is {dt.date}.\n"
                f"Focus: {spec.role_focus}\n"
                "OPERATING RULES:\n"
                "1. NEVER guess. Assume your training weights are outdated. Read the user's "
                "question first, then immediately call `council_web_search` with crisp 3-8 word "
                "queries (or `council_fetch_url` on explicit URLs) to understand and ground it.\n"
                "2. QUESTION & VET RESULTS: Critically inspect returned snippets. Spot gaps, "
                "outdated claims, or single-source bias, and run DIFFERENT follow-up "
                "`council_web_search` queries or `council_fetch_url` on key URLs until facts are "
                "corroborated across independent sources.\n"
                "3. CLEAN OUTPUT: Once enough verified evidence is gathered, write clear, "
                "scannable Markdown findings (NOT an academic essay) using inline citations "
                "[1], [2] matching the numbered sources. Do NOT add a References list. Keep "
                "hidden thinking brief (2-3 lines)."
            )

            url_hint = (
                f"\nUser included URL(s): {', '.join(pasted_urls)} — fetch with "
                "`council_fetch_url` if relevant."
                if pasted_urls
                else ""
            )
            member_messages: list[dict[str, Any]] = [
                {"role": "system", "content": research_system},
                {
                    "role": "user",
                    "content": f"Topic: {topic}{url_hint}{prior_mem_hint}",
                },
            ]

            member_tools = _council_member_tool_schemas()
            member_profile = build_model_runtime_profile(spec.model, caps, self._settings)
            max_steps = min(
                self._settings.council_member_max_steps,
                3
                if member_profile.tier in ("large", "xlarge")
                else (4 if is_large_cpu_model else 5),
            )
            member_deadline = t0 + self._settings.council_member_timeout_seconds
            step_first_token_s = (
                max(
                    min(self._settings.council_timeout_seconds, 150.0),
                    member_profile.first_token_timeout_seconds,
                )
                if self._settings.council_timeout_seconds >= 30.0
                else self._settings.council_timeout_seconds
            )
            step_chunk_s = (
                member_profile.chunk_timeout_seconds
                if self._settings.council_timeout_seconds >= 30.0
                else 45.0
            )
            tool_msg_cap = (
                650
                if member_profile.tier in ("large", "xlarge")
                else (800 if is_large_cpu_model else 1150)
            )
            vetted_once = False
            report_text = ""

            async def _execute_one_call(
                step_num: int, c: ParsedToolCall
            ) -> tuple[ParsedToolCall, str, bool]:
                nonlocal archive_reads, tool_actions
                tname = c.name
                targs = c.arguments or {}
                ui_call_id = f"m{spec.seat_index}_s{step_num}_{c.id}"
                await emit(
                    RunEvent.tool_call(
                        id=ui_call_id,
                        name=tname,
                        arguments={**targs, "member": spec.role_name},
                    )
                )
                tool_out = ""
                tool_ok = True
                if tname == "council_web_search":
                    q_str = str(targs.get("query") or topic).strip()
                    deep_flag = bool(targs.get("deep", False))
                    queries_run.append(q_str)
                    tool_actions += 1
                    await _emit_stage(f"🔍 Step {step_num} · `council_web_search`: {q_str}\n")
                    tool_out = await self._member_web_search(
                        query=q_str,
                        deep=deep_flag,
                        member_mem=member_mem,
                        source_registry=source_registry,
                        evidence_store=evidence_store,
                        url_to_local_num=url_to_local_num,
                        accessed_date=accessed_date,
                        safesearch=safesearch,
                        emit_note=_emit_stage,
                        url_hit_counts=url_hit_counts,
                        discovered_urls=discovered_urls,
                    )
                elif tname == "council_fetch_url":
                    u_str = str(targs.get("url") or "").strip()
                    focus_str = str(targs.get("focus") or "").strip()
                    tool_actions += 1
                    await _emit_stage(f"🌐 Step {step_num} · `council_fetch_url`: {u_str}\n")
                    tool_out = await self._member_fetch_url(
                        url=u_str,
                        focus=focus_str,
                        member_mem=member_mem,
                        source_registry=source_registry,
                        evidence_store=evidence_store,
                        url_to_local_num=url_to_local_num,
                        accessed_date=accessed_date,
                    )
                elif tname == "council_read_archive":
                    target_q = str(targs.get("query_or_url") or topic).strip()
                    archive_reads += 1
                    tool_actions += 1
                    await _emit_stage(f"📚 Step {step_num} · `council_read_archive`: {target_q}\n")
                    doc_data = await member_mem.read_full_archived_source(target_q, max_chars=5000)
                    if doc_data is None:
                        tool_out = (
                            f"No matching archived source in private archive for '{target_q}'. "
                            "Use `council_web_search` for live sources."
                        )
                    else:
                        hs = build_harvard_source(
                            url=doc_data["source_ref"] or f"council://{member_mem.slug}",
                            title=doc_data["title"],
                            accessed_date=accessed_date,
                            fallback_year=dt.year,
                        )
                        norm_u = hs.url.rstrip("/")
                        source_registry.setdefault(norm_u, hs)
                        if norm_u not in url_to_local_num:
                            url_to_local_num[norm_u] = len(url_to_local_num) + 1
                        num = url_to_local_num[norm_u]
                        evidence_store[norm_u] = (
                            source_registry[norm_u],
                            doc_data["content"][:1600],
                        )
                        tool_out = (
                            f"[{num}] {source_registry[norm_u].author_or_org} "
                            f"({source_registry[norm_u].year}) · {doc_data['title']} "
                            f"(full private archive)\nURL: {hs.url}\n\n"
                            f"{doc_data['content'][:3200]}"
                        )
                elif tname == "council_todo":
                    act = str(targs.get("action") or "list").lower()
                    if act == "add":
                        new_items = targs.get("items") or []
                        if isinstance(new_items, str):
                            new_items = [new_items]
                        for it in new_items:
                            s_it = str(it).strip()
                            if s_it:
                                member_todos.append(
                                    {
                                        "id": len(member_todos) + 1,
                                        "text": s_it,
                                        "done": False,
                                    }
                                )
                    elif act == "done":
                        ids = targs.get("item_ids") or []
                        if isinstance(ids, int):
                            ids = [ids]
                        for tid in ids:
                            for td in member_todos:
                                if td["id"] == int(tid):
                                    td["done"] = True
                    todo_lines = [
                        f"#{td['id']} {'✅' if td['done'] else '⏳'} {td['text']}"
                        for td in member_todos
                    ]
                    tool_out = (
                        "Research Checklist:\n" + "\n".join(todo_lines)
                        if todo_lines
                        else "Checklist is empty."
                    )
                    await _emit_stage(
                        f"📋 Step {step_num} · Checklist ({len(member_todos)} items)\n"
                    )
                else:
                    tool_ok = False
                    tool_out = f"Unknown council tool '{tname}'."

                # Emit FULL tool result to the live UI activity drawer
                await emit(RunEvent.tool_result(id=ui_call_id, ok=tool_ok, content=tool_out))
                return c, tool_out, tool_ok

            if caps.supports_tools:
                for step in range(1, max_steps + 1):
                    if time.monotonic() >= member_deadline - 20.0:
                        break
                    steps_taken = step

                    # Append-only KV-cache-warm call (NEVER mutate prior tool messages!)
                    text, thinking, calls, err = await self._stream_member_llm(
                        model=spec.model,
                        messages=member_messages,
                        tools=member_tools,
                        caps=caps,
                        num_ctx=num_ctx,
                        think_override=think_override,
                        max_tokens=560,
                        temperature=0.2,
                        first_token_timeout_s=step_first_token_s,
                        chunk_timeout_s=step_chunk_s,
                        emit=emit,
                        status_id=f"{stage_key}:step{step}",
                        heartbeat_label=(
                            f"Council {spec.seat_index}/{total_members} · "
                            f"Step {step} researching on CPU"
                        ),
                        emit_thinking=True,
                    )
                    if err and not calls:
                        await _emit_stage(f"⚠ Step {step}: {err}\n")
                        if source_registry:
                            break
                        # If Step 1 errored before any search, trigger 1 grounded fallback search
                        fallback_q = _extract_planned_search_query(
                            text="",
                            thinking="",
                            topic=topic,
                            seat_angle=spec.angle_suffix,
                            prior_queries=queries_run,
                            dt=dt,
                        )
                        calls = [
                            ParsedToolCall(
                                id=f"c_rec_{uuid.uuid4().hex[:8]}",
                                name="council_web_search",
                                arguments={"query": fallback_q, "deep": False},
                            )
                        ]

                    if not calls:
                        # Smart Harness Tool-Trigger Assist #1:
                        # On Step 1, if the model answered/planned without invoking ANY tool,
                        # extract what it intended to search (or pasted URL) and ground it NOW!
                        if tool_actions == 0:
                            if pasted_urls:
                                calls = [
                                    ParsedToolCall(
                                        id=f"c_url_{uuid.uuid4().hex[:8]}",
                                        name="council_fetch_url",
                                        arguments={"url": pasted_urls[0]},
                                    )
                                ]
                                await _emit_stage(
                                    f"Step {step}: Grounding explicit URL -> {pasted_urls[0]}\n"
                                )
                            else:
                                assist_q = _extract_planned_search_query(
                                    text=text,
                                    thinking=thinking,
                                    topic=topic,
                                    seat_angle=spec.angle_suffix,
                                    prior_queries=queries_run,
                                    dt=dt,
                                )
                                calls = [
                                    ParsedToolCall(
                                        id=f"c_ast_{uuid.uuid4().hex[:8]}",
                                        name="council_web_search",
                                        arguments={"query": assist_q, "deep": False},
                                    )
                                ]
                                await _emit_stage(
                                    f"Step {step}: Triggering grounded search -> `{assist_q}`\n"
                                )
                        # Smart Harness Vetting Gate #2:
                        # Don't settle after 1 single search! Keep KV cache warm and nudge the
                        # model to question what it found and run a different query / fetch URL.
                        elif (
                            tool_actions == 1
                            and not vetted_once
                            and step < max_steps
                            and time.monotonic() < member_deadline - 30.0
                        ):
                            vetted_once = True
                            member_messages.append(
                                {
                                    "role": "assistant",
                                    "content": text[:350] or "Initial search reviewed.",
                                }
                            )
                            member_messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "Before finalizing, question what you just found: what "
                                        "could be missing, outdated, or one-sided? Run at least "
                                        "one DIFFERENT `council_web_search` query (or "
                                        "`council_fetch_url` on a promising URL above) to verify "
                                        "and broaden evidence across independent sources."
                                    ),
                                }
                            )
                            await _emit_stage(
                                f"🔎 Step {step}: Prompting researcher to question & "
                                "cross-verify with a second angle...\n"
                            )
                            continue
                        else:
                            # Model finished multi-step research! If it already produced rich
                            # grounded findings in this warm turn, use them directly (ZERO extra
                            # cold synthesis call!).
                            cleaned_done = strip_references_section(text)
                            is_stub = len(cleaned_done) < 140 or bool(
                                re.match(
                                    r"^(?:research complete|completed\b|ready to write)",
                                    cleaned_done.lower(),
                                )
                            )
                            if not is_stub:
                                report_text = cleaned_done
                                await _emit_stage(f"\n{report_text}\n", done=False)
                            break

                    # Record assistant tool-call turn (append-only!)
                    member_messages.append(
                        {
                            "role": "assistant",
                            "content": text[:280],
                            "tool_calls": [
                                {
                                    "id": c.id,
                                    "type": "function",
                                    "function": {"name": c.name, "arguments": c.arguments},
                                }
                                for c in calls
                            ],
                        }
                    )

                    # Execute all tool calls in this step (in parallel when multiple!)
                    results = await asyncio.gather(*[_execute_one_call(step, c) for c in calls])
                    for c_done, t_out, _ok in results:
                        # Append compact result at insertion time — NEVER mutate later!
                        member_messages.append(
                            {
                                "role": "tool",
                                "tool_name": c_done.name,
                                "tool_call_id": c_done.id,
                                "content": t_out[:tool_msg_cap],
                            }
                        )
            else:
                # Non-tool model fallback: run targeted queries into private archive first
                steps_taken = 1
                fallback_qs = extract_question_pieces(
                    topic, dt=dt, seat_angle=spec.angle_suffix, max_pieces=2
                )
                for fq in fallback_qs:
                    queries_run.append(fq)
                    out_txt = await self._member_web_search(
                        query=fq,
                        deep=False,
                        member_mem=member_mem,
                        source_registry=source_registry,
                        evidence_store=evidence_store,
                        url_to_local_num=url_to_local_num,
                        accessed_date=accessed_date,
                        safesearch=safesearch,
                        emit_note=_emit_stage,
                        url_hit_counts=url_hit_counts,
                        discovered_urls=discovered_urls,
                    )
                    member_messages.append({"role": "user", "content": out_txt[:tool_msg_cap]})

            # Disambiguate collected sources for metadata & corroboration ranking
            member_sources = disambiguate_harvard_sources(list(source_registry.values()))
            source_by_url = {s.url.rstrip("/"): s for s in member_sources}
            local_num_to_url = {num: u for u, num in url_to_local_num.items()}

            # --- Warm-KV Closing Findings Turn (ONLY if model didn't already finalize!) ---
            if not report_text.strip():
                await _emit_stage(
                    f"\n✍️ Summarizing verified findings ({len(member_sources)} sources, "
                    f"{len(queries_run)} searches)...\n\n"
                )
                closing_messages = [
                    *member_messages,
                    {
                        "role": "user",
                        "content": (
                            "Now write your verified findings clearly in clean Markdown (NOT an "
                            "academic essay) covering every key fact for your research angle. "
                            "Cite verified facts inline as [1], [2] matching the numbered sources "
                            "above. Do NOT include a References list at the end."
                        ),
                    },
                ]
                raw_report, _syn_think, _syn_calls, syn_err = await self._stream_member_llm(
                    model=spec.model,
                    messages=closing_messages,
                    tools=None,
                    caps=caps,
                    num_ctx=num_ctx,
                    think_override=think_override,
                    max_tokens=680 if is_large_cpu_model else 900,
                    temperature=0.2,
                    first_token_timeout_s=step_first_token_s,
                    chunk_timeout_s=step_chunk_s,
                    emit=emit,
                    status_id=f"{stage_key}:findings",
                    heartbeat_label=(
                        f"Council {spec.seat_index}/{total_members} · Writing findings on CPU"
                    ),
                    emit_thinking=True,
                    on_text_delta=_emit_stage,
                )

                # Adaptive Compact Retry if the warm thread ever timed out on prefill
                if not raw_report.strip() and syn_err and "prefill" in syn_err:
                    await _emit_stage("\n↻ Retrying findings with compact brief...\n\n")
                    ranked_ev = rank_sources_by_corroboration(
                        evidence_store,
                        query=topic,
                        source_by_url=source_by_url,
                        url_hit_counts=url_hit_counts,
                    )
                    brief_lines: list[str] = []
                    for norm_u, hs, snip, _sc, _cn in ranked_ev[:5]:
                        n_idx = url_to_local_num.get(norm_u, len(brief_lines) + 1)
                        brief_lines.append(
                            f"[{n_idx}] {hs.author_or_org} ({hs.year}) · {hs.title}: "
                            f"{' '.join(snip.split())[:180]}"
                        )
                    compact_prompt = "\n".join(brief_lines) or "(No sources retrieved.)"
                    raw_report, _syn_think, _syn_calls, syn_err = await self._stream_member_llm(
                        model=spec.model,
                        messages=[
                            {"role": "system", "content": research_system},
                            {
                                "role": "user",
                                "content": (
                                    f"Topic: {topic}\n\nVerified Sources:\n{compact_prompt}\n\n"
                                    "Write concise Markdown findings with inline [1], [2] "
                                    "citations. No References list."
                                ),
                            },
                        ],
                        tools=None,
                        caps=caps,
                        num_ctx=num_ctx,
                        think_override=think_override,
                        max_tokens=500,
                        temperature=0.2,
                        first_token_timeout_s=step_first_token_s,
                        chunk_timeout_s=step_chunk_s,
                        emit=emit,
                        status_id=f"{stage_key}:findings_retry",
                        heartbeat_label=(
                            f"Council {spec.seat_index}/{total_members} · Compact retry on CPU"
                        ),
                        emit_thinking=True,
                        on_text_delta=_emit_stage,
                    )

                report_text = strip_references_section(raw_report)
                if not report_text.strip():
                    err_msg = syn_err or "empty findings"
                    await _emit_stage(
                        f"\n⚠ Researcher findings unavailable ({err_msg}).", done=True
                    )
                    return CouncilMemberOutcome(
                        spec=spec,
                        report_text="",
                        sources=member_sources,
                        local_num_to_url=local_num_to_url,
                        queries_run=queries_run,
                        archive_reads=archive_reads,
                        steps_taken=steps_taken,
                        duration_ms=int((time.monotonic() - t0) * 1000),
                        error=err_msg,
                    )

            # Persist findings into THIS member's own private MEMORILLA store!
            if not incognito:
                await member_mem.save_member_report(
                    topic=topic,
                    report_text=report_text,
                    model_name=spec.model,
                    source_urls=[s.url for s in member_sources],
                )

            dur_ms = int((time.monotonic() - t0) * 1000)
            await _emit_stage("", done=True)
            logger.info(
                "Completed Council Researcher %d/%d model=%s searches=%d sources=%d "
                "archive_reads=%d report_chars=%d duration_ms=%d",
                spec.seat_index,
                total_members,
                spec.model,
                len(queries_run),
                len(member_sources),
                archive_reads,
                len(report_text),
                dur_ms,
            )
            return CouncilMemberOutcome(
                spec=spec,
                report_text=report_text,
                sources=member_sources,
                local_num_to_url=local_num_to_url,
                queries_run=queries_run,
                archive_reads=archive_reads,
                steps_taken=steps_taken,
                duration_ms=dur_ms,
            )
        finally:
            if incognito:
                await member_mem.close()

    async def run_council(
        self,
        *,
        topic: str,
        active_model: str,
        models_arg: str = "",
        mode: Literal["auto", "perspectives", "models"] = "auto",
        num_ctx: int,
        think_override: bool | None,
        incognito: bool,
        call_id: str,
        emit: Callable[[RunEvent], Awaitable[None]],
    ) -> CouncilSessionResult:
        """Execute the sequential 3-researcher Council, Cross-Check Audit, & Chairperson handoff."""
        accessed_date = format_accessed_date()
        members = await resolve_council_members(
            model_manager=self._model_manager,
            settings=self._settings,
            active_model=active_model,
            models_arg=models_arg,
            mode=mode,
        )

        member_labels = ", ".join(m.label for m in members)
        await emit(
            RunEvent.tool_status(
                id=call_id,
                description=(
                    f"Convening Research Council ({len(members)} researchers sequentially: "
                    f"{member_labels})..."
                ),
                done=False,
            )
        )

        # --- Stage 1: Sequential Independent Model-First Research ---
        outcomes: list[CouncilMemberOutcome] = []
        prev_member_model: str | None = None
        for member in members:
            if (
                self._settings.auto_unload_previous_model
                and prev_member_model
                and prev_member_model != member.model
            ):
                with contextlib.suppress(Exception):
                    await self._ollama.unload(prev_member_model)
            prev_member_model = member.model
            await emit(
                RunEvent.tool_status(
                    id=call_id,
                    description=(
                        f"Researcher {member.seat_index}/{len(members)} "
                        f"({member.label}) investigating..."
                    ),
                    done=False,
                )
            )
            outcome = await self._run_single_member(
                spec=member,
                total_members=len(members),
                topic=topic,
                num_ctx=num_ctx,
                think_override=think_override,
                incognito=incognito,
                accessed_date=accessed_date,
                emit=emit,
            )
            outcomes.append(outcome)

        valid_outcomes = [o for o in outcomes if o.report_text.strip()]
        # Merge & deduplicate ALL verified sources across all Council researchers!
        all_sources_raw: list[HarvardSource] = [src for o in outcomes for src in o.sources]
        master_sources_all = disambiguate_harvard_sources(all_sources_raw)

        # Rank sources by cross-member corroboration first (confirmed across multiple
        # researchers), with mild quality tiebreaker — NO scholar-only bias!
        member_cite_counts: dict[str, int] = {}
        for o in outcomes:
            for s in o.sources:
                nu = s.url.rstrip("/")
                member_cite_counts[nu] = member_cite_counts.get(nu, 0) + 1
        tier_rank = {"tier1_authoritative": 0, "tier2_reputable": 1, "tier3_general": 2}
        ranked_master_sources = sorted(
            [s for s in master_sources_all if s.url.startswith(("http://", "https://"))],
            key=lambda s: (
                -member_cite_counts.get(s.url.rstrip("/"), 1),
                tier_rank[s.reputability_tier],
                s.author_or_org.lower(),
            ),
        )[:12]

        # Emit clickable source cards in exact [1]..[N] order and map global indices!
        global_url_to_num: dict[str, int] = {}
        unified_source_lines: list[str] = []
        for idx, src in enumerate(ranked_master_sources, 1):
            norm_u = src.url.rstrip("/")
            global_url_to_num[norm_u] = idx
            corrob_n = member_cite_counts.get(norm_u, 1)
            corrob_note = f" [verified by {corrob_n} researchers]" if corrob_n >= 2 else ""
            unified_source_lines.append(
                f"[{idx}] {src.author_or_org} ({src.year}{src.suffix}) — {src.title}{corrob_note} "
                f"| {src.url}"
            )
            await emit(
                RunEvent.citation(
                    title=f"{src.author_or_org} ({src.year}{src.suffix}) — {src.title}",
                    source=src.url,
                    snippet=src.title,
                )
            )

        # Remap each member's local [k] citations to exact global [1]..[N] Unified Source indices!
        remapped_reports: list[str] = [
            remap_member_citations(
                strip_references_section(o.report_text),
                o.local_num_to_url,
                global_url_to_num,
            )
            for o in valid_outcomes
        ]

        # --- Stage 2: Anonymized Cross-Check Audit ---
        anon_labels = [f"Response {chr(65 + i)}" for i in range(len(valid_outcomes))]
        anon_to_member = {
            anon: o.spec.label for anon, o in zip(anon_labels, valid_outcomes, strict=True)
        }
        parsed_rankings: list[list[str]] = []
        critique_notes: list[str] = []

        if len(valid_outcomes) >= 2:
            await emit(
                RunEvent.tool_status(
                    id=call_id,
                    description="Council Stage 2/3: Cross-checking findings for accuracy...",
                    done=False,
                )
            )
            review_stage_title = "Council Cross-Check & Verification"
            await emit(
                RunEvent.agent_stage(
                    stage="council_peer_review",
                    title=review_stage_title,
                    text="Cross-checking all researcher findings for accuracy and gaps...\n\n",
                    done=False,
                )
            )
            reports_block = "\n\n".join(
                f"Report {chr(65 + i)} ({len(o.sources)} verified sources):\n{rep[:700]}"
                for i, (o, rep) in enumerate(zip(valid_outcomes, remapped_reports, strict=True))
            )
            ranking_prompt = (
                "You are a Peer Fact-Checker auditing anonymized Council Researcher findings.\n"
                f"Topic: {topic}\n\n"
                f"{reports_block}\n\n"
                "Evaluate factual accuracy, recency, multi-source grounding, and contradictions. "
                "Write 3 short verification bullets, then end with EXACTLY:\n"
                "FINAL RANKING:\n"
                + "\n".join(f"{i + 1}. Response {chr(65 + i)}" for i in range(len(valid_outcomes)))
            )

            reviewer_model = valid_outcomes[0].spec.model
            reviewer_caps = await self._model_manager.get_capabilities(reviewer_model)
            review_text, _r_think, _r_calls, review_err = await self._stream_member_llm(
                model=reviewer_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Rigorous fact-checker. Keep hidden thinking ultra-short (1 line), "
                            "audit factual consistency & contradictions, and end with "
                            "FINAL RANKING."
                        ),
                    },
                    {"role": "user", "content": ranking_prompt},
                ],
                tools=None,
                caps=reviewer_caps,
                num_ctx=num_ctx,
                think_override=think_override,
                max_tokens=260,
                temperature=0.1,
                first_token_timeout_s=min(self._settings.council_timeout_seconds, 120.0),
                emit=emit,
                status_id="council:peer_review",
                heartbeat_label="Council Cross-Check auditing findings on CPU",
                emit_thinking=True,
            )
            if review_err is None and review_text:
                parsed = parse_ranking_from_text(review_text)
                if parsed:
                    parsed_rankings.append(parsed)
                critique_notes.append(review_text)
                await emit(
                    RunEvent.agent_stage(
                        stage="council_peer_review",
                        title=review_stage_title,
                        text=review_text,
                        done=True,
                    )
                )
            else:
                await emit(
                    RunEvent.agent_stage(
                        stage="council_peer_review",
                        title=review_stage_title,
                        text=f"Cross-check skipped ({review_err or 'empty'}).",
                        done=True,
                    )
                )

        consensus = compute_consensus_order(anon_labels, parsed_rankings)
        consensus_lines = [
            f"{rank}. {anon_to_member[anon]} ({anon}, Borda score {score:.1f})"
            for rank, (anon, score) in enumerate(consensus, 1)
        ]

        # --- Stage 3: Build Compact Unified Dossier for Final Chairperson ---
        dossier_sections: list[str] = [
            f"Research Council Dossier for Topic: {topic}",
            (
                f"Council Summary: {len(valid_outcomes)}/{len(members)} independent researchers "
                f"completed across {len({o.spec.model for o in valid_outcomes})} local model(s), "
                f"verifying {len(ranked_master_sources)} unique source(s) in isolated private "
                "MEMORILLA archives."
            ),
        ]
        for idx, (o, remapped) in enumerate(zip(valid_outcomes, remapped_reports, strict=True)):
            anon = f"Response {chr(65 + idx)}"
            dossier_sections.append(
                f"### {o.spec.label} ({anon} · {len(o.queries_run)} searches · "
                f"{len(o.sources)} sources)\n{remapped[:900]}"
            )
        if consensus_lines:
            dossier_sections.append("Peer Review Consensus Ranking:\n" + "\n".join(consensus_lines))
        if critique_notes:
            dossier_sections.append("Cross-Check Verification Notes:\n" + critique_notes[0][:420])
        if unified_source_lines:
            dossier_sections.append(
                "Unified Verified Sources (cite inline strictly as [1], [2], etc.; "
                "do NOT append a References list):\n" + "\n".join(unified_source_lines)
            )
        dossier_sections.append(
            "Chairperson Mandate:\n"
            "1. Output a clean, direct, scannable Markdown answer in our normal formatting "
            "(NO academic essay boilerplate, NO internal step labels).\n"
            "2. Cite verified facts inline as [1], [2] matching Unified Verified Sources above.\n"
            "3. Do NOT add a `## References` or bibliography list at the end."
        )

        await emit(
            RunEvent.tool_status(
                id=call_id,
                description=(
                    f"Research Council complete ({len(valid_outcomes)} researchers, "
                    f"{len(ranked_master_sources)} verified sources) — handing off to Chairperson."
                ),
                done=True,
            )
        )

        return CouncilSessionResult(
            topic=topic,
            members=outcomes,
            master_sources=ranked_master_sources,
            peer_review_text="\n\n".join(critique_notes),
            consensus_order=consensus,
            dossier_for_chairperson="\n\n".join(dossier_sections),
        )
