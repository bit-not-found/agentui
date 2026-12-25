"""Extensive Research Tool (`deep_research`) paired with the `/research` Agent Skill.

Replaces the always-on Research Agent overhead on normal runs with an explicit,
high-signal research tool invoked via `/research <topic>` or on demand:
- Plans 2-4 focused, standalone keyword queries across distinct angles
- Searches SearXNG/DDG concurrently and filters boilerplate/login-wall noise
- Crawls diverse authoritative pages with trafilatura extraction & BM25 passage scoring
- Registers every source in the canonical `SourceRegistry` (stable `[1]..[N]` IDs)
- Returns a clean, structured Research Dossier with per-source summaries
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from core.agent.events import RunEvent
from core.agent.query_rewriter import rewrite_queries_deterministic
from core.config import Settings
from core.memory.store import MemoryStore
from core.rag.chunker import score_and_select_chunks
from core.rag.crawler import WebCrawler
from core.rag.extractor import ExtractedPage, is_boilerplate_snippet, normalize_domain
from core.rag.query_analyzer import (
    decompose_search_queries,
    get_datetime_context,
    inject_comparison_year,
    sanitize_search_query,
)
from core.rag.retriever import WebRagStore, extract_query_terms
from core.rag.search import SearchHit, WebSearchClient, is_non_text_media_url
from core.rag.sources import SourceRegistry, strip_url_query_params
from core.tools.base import ToolContext, ToolResult, ToolSource
from core.tools.native import build_tool_from_callable
from core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_WHITESPACE_RE = re.compile(r"\s+")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s*")
_LEADING_RESEARCH_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:do\s+(?:an?\s+)?(?:extensive|deep|thorough|comprehensive)\s+)?"
    r"(?:research|investigate|compare|analyze|survey|explore|summarize)\s+"
    r"(?:on\s+|into\s+|about\s+|the\s+)?",
    re.IGNORECASE,
)


@dataclass
class _SourceSummaryEntry:
    """Canonical source record paired with its clean summary and grounded excerpts."""

    citation_id: int
    title: str
    domain: str
    url: str
    published_at: str | None
    summary: str
    excerpts: list[str]
    from_full_page: bool


def _is_excluded_domain(url: str, excluded_domains: Sequence[str]) -> bool:
    domain = normalize_domain(url).lower()
    if not domain:
        return False
    return any(domain == d.lower() or domain.endswith(f".{d.lower()}") for d in excluded_domains)


def _is_archivable_page(page: ExtractedPage) -> bool:
    if page.looks_like_js_shell or page.blocked_reason:
        return False
    if is_non_text_media_url(page.url):
        return False
    return page.word_count >= 25 and len(page.text.strip()) >= 140


def plan_research_queries(
    topic: str,
    angles: Sequence[str] | None = None,
    *,
    max_queries: int = 4,
    timezone_name: str | None = None,
) -> list[str]:
    """Build 2-4 clean, standalone, deduplicated keyword queries for extensive research."""
    dt = get_datetime_context(timezone_name)
    cap = max(1, min(int(max_queries), 5))
    planned: list[str] = []
    seen: set[str] = set()

    def _add(raw_q: str) -> None:
        trimmed = _LEADING_RESEARCH_VERB_RE.sub("", raw_q.strip()).strip() or raw_q.strip()
        cleaned = sanitize_search_query(trimmed, dt=dt, max_words=10)
        if not cleaned:
            return
        cleaned = inject_comparison_year(cleaned, dt, original_prompt=topic)
        key = cleaned.lower()
        if key not in seen and len(planned) < cap:
            seen.add(key)
            planned.append(cleaned)

    # 1. Explicit caller-provided angles take priority
    if angles:
        for angle in angles:
            if isinstance(angle, str) and angle.strip():
                _add(angle)

    # 2. Decompose & rewrite the primary topic cleanly
    if len(planned) < cap:
        for q in decompose_search_queries(topic, max_queries=cap):
            _add(q)
    if len(planned) < cap:
        for q in rewrite_queries_deterministic(topic, dt=dt, max_queries=cap):
            _add(q)

    # 3. For broad single-query topics, add complementary investigative angles
    if len(planned) == 1 and cap >= 2:
        base = planned[0]
        base_lower = base.lower()
        base_words = base.split()
        core = " ".join(base_words[:7])
        if core:
            if not any(
                w in base_lower for w in ("analysis", "overview", "explained", "architecture")
            ):
                _add(f"{core} overview key facts")
            if len(planned) < cap and not any(
                w in base_lower for w in ("comparison", "pros", "cons", "benchmark", "review")
            ):
                _add(f"{core} analysis benchmarks tradeoffs")
            if len(planned) < cap and str(dt.year) not in base_lower:
                _add(f"{core} latest developments {dt.year}")

    return planned or ([topic.strip()[:90]] if topic.strip() else [])


def summarize_source_passages(
    passages: Sequence[str],
    *,
    title: str = "",
    query_terms: Sequence[str] = (),
    max_chars: int = 420,
) -> str:
    """Distill clean, non-boilerplate sentences from a source's top retrieved passages."""
    terms = [t.lower() for t in query_terms if len(t) >= 2]
    title_norm = _WHITESPACE_RE.sub(" ", title).strip().lower()
    candidates: list[tuple[float, int, str]] = []
    seen_sent: set[str] = set()
    order = 0

    for p_idx, raw_passage in enumerate(passages):
        text = raw_passage.strip()
        if not text or is_boilerplate_snippet(text):
            continue
        # Strip leading markdown heading markers while preserving content
        lines = []
        for raw_line in text.splitlines():
            ln = _MARKDOWN_HEADING_RE.sub("", raw_line).strip()
            if ln and not is_boilerplate_snippet(ln):
                lines.append(ln)
        joined = _WHITESPACE_RE.sub(" ", " ".join(lines)).strip()
        if not joined:
            continue

        sentences = _SENTENCE_SPLIT_RE.split(joined)
        for s_idx, sent in enumerate(sentences):
            s = sent.strip(" -•*\t")
            if len(s) < 28 or is_boilerplate_snippet(s):
                continue
            s_lower = s.lower()
            if title_norm and s_lower == title_norm:
                continue
            dedup_key = re.sub(r"[^a-z0-9]+", " ", s_lower).strip()[:90]
            if not dedup_key or dedup_key in seen_sent:
                continue
            seen_sent.add(dedup_key)

            term_hits = sum(1 for t in terms if t in s_lower)
            has_digits = 0.2 if re.search(r"\d", s) else 0.0
            lead_bonus = 0.35 if (p_idx == 0 and s_idx == 0) else (0.15 if s_idx == 0 else 0.0)
            score = (term_hits * 1.2) + has_digits + lead_bonus
            candidates.append((score, order, s))
            order += 1

    if not candidates:
        fallback = _WHITESPACE_RE.sub(" ", " ".join(p.strip() for p in passages if p.strip()))
        return fallback[:max_chars].strip()

    # Pick top-scoring sentences, then restore natural reading order
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, str]] = []
    used_chars = 0
    for _score, idx, sent in candidates:
        if len(chosen) >= 3:
            break
        add_len = len(sent) + (1 if chosen else 0)
        if chosen and used_chars + add_len > max_chars:
            continue
        chosen.append((idx, sent))
        used_chars += add_len

    chosen.sort(key=lambda item: item[0])
    summary = " ".join(sent for _, sent in chosen).strip()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return summary


def format_research_dossier(
    *,
    topic: str,
    queries: Sequence[str],
    entries: Sequence[_SourceSummaryEntry],
    max_excerpt_chars: int = 320,
) -> str:
    """Format canonical retrieved sources into a clear, source-summarized research dossier."""
    q_line = " | ".join(f'"{q}"' for q in queries)
    lines: list[str] = [
        f"Extensive Research Dossier — {topic}",
        f"Queries searched ({len(queries)}): {q_line}",
        f"Sources gathered: {len(entries)}",
        "",
        "### Retrieved Source Summaries",
    ]
    for entry in entries:
        meta_parts = [entry.domain]
        if entry.published_at:
            meta_parts.append(entry.published_at)
        meta_parts.append("full page" if entry.from_full_page else "search snippet")
        meta_str = ", ".join(meta_parts)
        lines.append(f"[{entry.citation_id}] {entry.title} ({meta_str})")
        lines.append(f"Summary: {entry.summary}")
        if entry.excerpts:
            top_excerpt = _WHITESPACE_RE.sub(" ", entry.excerpts[0]).strip()
            if top_excerpt and top_excerpt.lower() != entry.summary.lower():
                if len(top_excerpt) > max_excerpt_chars:
                    top_excerpt = (
                        top_excerpt[: max_excerpt_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
                    )
                lines.append(f"Key excerpt: {top_excerpt}")
        lines.append("")

    lines.append(
        "Grounding instructions: Answer directly using ONLY these retrieved sources. "
        "Cite facts inline with exact canonical IDs ([1], [2], etc.), and include clear "
        "per-source summaries of the relevant retrieved sources. Do not guess missing facts "
        "or append raw URLs."
    )
    return "\n".join(lines).strip()


def register_research_tool(
    registry: ToolRegistry,
    *,
    settings: Settings,
    rag_store: WebRagStore,
    search_client: WebSearchClient,
    crawler: WebCrawler,
    memory_store: MemoryStore | None = None,
) -> None:
    """Register the `deep_research` Agent Skill tool into the unified ToolRegistry."""

    async def deep_research(
        topic: str,
        angles: list[str] | None = None,
        max_queries: int = 4,
        max_sources: int = 8,
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """Run extensive multi-query web research and return clear per-source summaries.

        :param topic: The research topic or question to investigate thoroughly.
        :param angles: Optional list of 2-4 specific sub-queries or angles to search.
        :param max_queries: Maximum number of focused sub-queries to execute (1-5, default 4).
        :param max_sources: Maximum number of distinct sources to summarize (2-12, default 8).
        """
        clean_topic = (topic or "").strip()
        if not clean_topic:
            return ToolResult(ok=False, content="Error: research topic cannot be empty.")

        incognito = bool(ctx and isinstance(ctx.user, dict) and ctx.user.get("incognito"))
        safesearch = 0 if incognito else None
        source_cap = max(2, min(int(max_sources), 12))
        queries = plan_research_queries(
            clean_topic,
            angles=angles,
            max_queries=max_queries,
            timezone_name=settings.timezone,
        )

        async def _emit(event: RunEvent) -> None:
            if ctx is not None:
                await ctx.emit(event)

        await _emit(
            RunEvent.tool_status(
                id="deep_research",
                description=(
                    f"Researching {len(queries)} angle(s): "
                    + "; ".join(f'"{q}"' for q in queries[:3])
                ),
                done=False,
            )
        )

        # 1. Execute planned searches concurrently across SearXNG / DDG
        async def _run_one_search(q: str) -> list[SearchHit]:
            try:
                return await search_client.search(
                    q,
                    max_results=max(settings.web_search_max_results, 6),
                    safesearch=safesearch,
                )
            except Exception as exc:
                logger.warning("deep_research search failed (%s)", type(exc).__name__)
                return []

        search_batches = await asyncio.gather(*(_run_one_search(q) for q in queries))

        # Deduplicate hits by canonical stripped URL while preserving rank & domain diversity
        all_hits: list[SearchHit] = []
        seen_urls: set[str] = set()
        for batch in search_batches:
            if batch and not incognito:
                with contextlib.suppress(Exception):
                    await rag_store.index_search_snippets(batch)
            for hit in batch:
                if is_non_text_media_url(hit.url):
                    continue
                if _is_excluded_domain(hit.url, settings.web_exclude_domains):
                    continue
                canon_url = strip_url_query_params(hit.url).rstrip("/")
                if not canon_url or canon_url in seen_urls:
                    continue
                seen_urls.add(canon_url)
                all_hits.append(hit)

        # 2. One broadened fallback search if Round 1 yielded fewer than 2 distinct hits
        if len(all_hits) < 2:
            fallback_q = sanitize_search_query(clean_topic, max_words=6)
            if fallback_q and fallback_q.lower() not in {q.lower() for q in queries}:
                queries.append(fallback_q)
                extra_hits = await _run_one_search(fallback_q)
                if extra_hits and not incognito:
                    with contextlib.suppress(Exception):
                        await rag_store.index_search_snippets(extra_hits)
                for hit in extra_hits:
                    if is_non_text_media_url(hit.url) or _is_excluded_domain(
                        hit.url, settings.web_exclude_domains
                    ):
                        continue
                    canon_url = strip_url_query_params(hit.url).rstrip("/")
                    if canon_url and canon_url not in seen_urls:
                        seen_urls.add(canon_url)
                        all_hits.append(hit)

        if not all_hits:
            await _emit(
                RunEvent.tool_status(
                    id="deep_research",
                    description="No web sources found for research topic.",
                    done=True,
                )
            )
            return ToolResult(
                ok=True,
                content=(
                    f"Extensive Research Dossier — {clean_topic}\n"
                    f"Queries searched: {', '.join(queries)}\n"
                    "Sources gathered: 0\n\n"
                    "No web results were returned for these queries. Try refining the topic "
                    "or running targeted web_search queries."
                ),
            )

        # 3. Pick diverse top URLs for full-page extraction (1 per domain first, then fill)
        crawl_target = min(source_cap, max(settings.web_crawl_max_urls, 6))
        urls_to_crawl: list[str] = []
        hit_by_canon: dict[str, SearchHit] = {
            strip_url_query_params(h.url).rstrip("/"): h for h in all_hits
        }
        picked_domains: set[str] = set()
        for hit in all_hits:
            if len(urls_to_crawl) >= crawl_target:
                break
            dom = normalize_domain(hit.url)
            if dom and dom not in picked_domains:
                picked_domains.add(dom)
                urls_to_crawl.append(hit.url)
        for hit in all_hits:
            if len(urls_to_crawl) >= crawl_target:
                break
            if hit.url not in urls_to_crawl:
                urls_to_crawl.append(hit.url)

        await _emit(
            RunEvent.tool_status(
                id="deep_research",
                description=f"Extracting & summarizing {len(urls_to_crawl)} sources...",
                done=False,
            )
        )

        # 4. Crawl pages cleanly with trafilatura + archive to Memorilla/RAG
        crawled_pages: list[ExtractedPage] = []
        crawl_budget = max(settings.web_gather_deadline_seconds, 18.0)
        try:
            outcomes = await asyncio.wait_for(
                crawler.crawl_urls_detailed(urls_to_crawl),
                timeout=crawl_budget,
            )
        except TimeoutError:
            outcomes = []
        except Exception as exc:
            logger.warning("deep_research crawl failed (%s)", type(exc).__name__)
            outcomes = []

        for outcome in outcomes:
            if not (outcome.ok and outcome.page is not None):
                continue
            page = outcome.page
            if page.looks_like_js_shell or page.blocked_reason:
                continue
            if not incognito:
                with contextlib.suppress(Exception):
                    await rag_store.index_page(
                        page,
                        ttl_seconds=settings.rag_cache_ttl_evergreen_seconds,
                    )
                if (
                    _is_archivable_page(page)
                    and memory_store is not None
                    and settings.memory_enabled
                ):
                    with contextlib.suppress(Exception):
                        await memory_store.archive_web_page(page)
            if page.word_count >= 15 and page.text.strip():
                crawled_pages.append(page)

        # 5. Score passages per crawled source, register in canonical SourceRegistry & summarize
        src_registry = (
            ctx.source_registry
            if (ctx is not None and ctx.source_registry is not None)
            else SourceRegistry()
        )
        query_terms = extract_query_terms(" ".join([clean_topic, *queries]))
        entries: list[_SourceSummaryEntry] = []
        included_canon_urls: set[str] = set()

        for page in crawled_pages:
            if len(entries) >= source_cap:
                break
            canon = strip_url_query_params(page.url).rstrip("/")
            if canon in included_canon_urls:
                continue
            scored = score_and_select_chunks(
                page,
                clean_topic,
                min_tokens=300,
                max_tokens=500,
                top_k=3,
            )
            passage_texts = [sp.content for sp in scored if not is_boilerplate_snippet(sp.content)]
            if not passage_texts and page.text.strip():
                passage_texts = [page.text.strip()[:1200]]
            if not passage_texts:
                continue

            matching_hit = hit_by_canon.get(canon)
            title = (page.title or (matching_hit.title if matching_hit else "") or page.url).strip()
            published_at = page.published_at or (
                matching_hit.published_at if matching_hit else None
            )
            summary = summarize_source_passages(
                passage_texts,
                title=title,
                query_terms=query_terms,
                max_chars=420,
            )
            if not summary or is_boilerplate_snippet(summary):
                continue

            rec = src_registry.register(
                page.url,
                title=title,
                snippet=summary[:240],
                passage="\n\n".join(passage_texts[:2]),
                published_at=published_at,
            )
            included_canon_urls.add(canon)
            entries.append(
                _SourceSummaryEntry(
                    citation_id=rec.int_id,
                    title=rec.title,
                    domain=rec.domain or normalize_domain(rec.url),
                    url=rec.url,
                    published_at=rec.published_at,
                    summary=summary,
                    excerpts=passage_texts[:2],
                    from_full_page=True,
                )
            )

        # Supplement with high-signal search snippets from distinct uncrawled domains
        for hit in all_hits:
            if len(entries) >= source_cap:
                break
            canon = strip_url_query_params(hit.url).rstrip("/")
            if canon in included_canon_urls:
                continue
            snip = hit.snippet.strip()
            if not snip or len(snip) < 25 or is_boilerplate_snippet(snip):
                continue
            summary = summarize_source_passages(
                [snip],
                title=hit.title or hit.url,
                query_terms=query_terms,
                max_chars=340,
            )
            if not summary or is_boilerplate_snippet(summary):
                continue
            rec = src_registry.register(
                hit.url,
                title=(hit.title or hit.url).strip(),
                snippet=summary[:240],
                passage=snip,
                published_at=hit.published_at,
            )
            included_canon_urls.add(canon)
            entries.append(
                _SourceSummaryEntry(
                    citation_id=rec.int_id,
                    title=rec.title,
                    domain=rec.domain or normalize_domain(rec.url),
                    url=rec.url,
                    published_at=rec.published_at,
                    summary=summary,
                    excerpts=[snip],
                    from_full_page=False,
                )
            )

        # 6. Emit canonical UI source cards 1:1 with SourceRegistry IDs
        for entry in entries:
            await _emit(
                RunEvent.citation(
                    id=str(entry.citation_id),
                    title=entry.title,
                    source=entry.url,
                    snippet=entry.summary[:240],
                )
            )

        await _emit(
            RunEvent.tool_status(
                id="deep_research",
                description=(
                    f"Gathered & summarized {len(entries)} source(s) across {len(queries)} queries."
                ),
                done=True,
            )
        )

        dossier = format_research_dossier(
            topic=clean_topic,
            queries=queries,
            entries=entries,
        )
        return ToolResult(ok=True, content=dossier)

    registry.register(
        build_tool_from_callable(
            deep_research,
            tool_id="skill:deep_research",
            name="deep_research",
            source=ToolSource.SKILL,
            enabled=True,
            requires_approval=False,
            compact_description=(
                "Run extensive multi-query web research, crawl diverse sources, and return "
                "clear per-source summaries with canonical [1]..[N] citations."
            ),
            compact_parameters={
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "angles": {"type": "array", "items": {"type": "string"}},
                    "max_queries": {"type": "integer"},
                    "max_sources": {"type": "integer"},
                },
                "required": ["topic"],
            },
        )
    )
